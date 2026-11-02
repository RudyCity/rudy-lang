#!/usr/bin/env python3
"""R8-E12 bounded local CPU-affinity comparative process probe (NOT Instabox).

Runs the exact same 21-token math prompt, with one generated greedy token,
native GGUF model variants sequentially under a four-logical-CPU affinity.
One sample per variant is diagnostic only: no statistical latency claim.
Do not run in the same process or mix results from competing workloads.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import time
import psutil

EXE=Path("build/lfm3_r8e12_isolated/Release/rudy_test.exe")
MODELS={
  "Q4_K_M":"G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf",
  "Q6_K":"build/lfm3_r8e12_official/LFM3-1.7B-Q6_K.gguf",
  "Q8_0":"build/lfm3_r8e12_official/LFM3-1.7B-Q8_0.gguf",
}
OUT=Path("docs/audits/2026-11-02-rudy-r8e12-local-affinity-one-sample-per-quant.json")
def main():
    if not EXE.exists():raise RuntimeError("Missing isolated MSVC Release binary")
    if any(not Path(p).is_file() for p in MODELS.values()):
        raise RuntimeError("Missing original verified variant")
    rows=[]
    for quant,path in MODELS.items():
        env=os.environ.copy()
        env.update({
            "RUDY_LFM3_GGUF_PATH":str(Path(path).resolve()),
            "RUDY_LFM3_OFFICIAL_TRACE_CASE":"math_id",
            "RUDY_LFM3_OFFICIAL_TRACE_TOKENS":"1",
            "RUDY_LFM3_MATVEC_WORKERS":"4",
            "RUDY_LFM3_OFFICIAL_TRACE_FILE":str(Path(f"build/lfm3_r8e12_bench_{quant}.json").resolve()),
        })
        log=Path(f"build/lfm3_r8e12_bench_{quant}.log")
        start=time.monotonic()
        with log.open("wb") as fd:
            proc=subprocess.Popen([str(EXE.resolve()),"testNativeLFM3OfficialTraceSuite"],
                env=env,stdout=fd,stderr=subprocess.STDOUT)
            p=psutil.Process(proc.pid)
            allowed=p.cpu_affinity()
            if len(allowed)<4:
                proc.terminate();proc.wait()
                raise RuntimeError("4 CPU logical IDs not available")
            selected=allowed[:4]
            p.cpu_affinity(selected)
            max_rss=0
            peak_wset=0
            while proc.poll() is None:
                try:
                    m=p.memory_info()
                    max_rss=max(max_rss,m.rss)
                    peak_wset=max(peak_wset,getattr(m,"peak_wset",m.rss))
                except (psutil.NoSuchProcess,psutil.AccessDenied):
                    break
                time.sleep(.08)
            code=proc.wait()
        elapsed=time.monotonic()-start
        if code!=0:
            raise RuntimeError(f"{quant} failed {code}: {log.read_text(errors='replace')[-1500:]}")
        native=json.loads(Path(env["RUDY_LFM3_OFFICIAL_TRACE_FILE"]).read_text(encoding="utf8"))
        if native.get("generated_token_ids")!=[24359 if quant!="Q4_K_M" else 873]:
            raise RuntimeError(f"Unexpected native greedy token for {quant}")
        rows.append({
            "quant":quant,"file_gib":round(Path(path).stat().st_size/2**30,4),
            "wall_seconds":round(elapsed,3),
            "rss_peak_sampled_mib":round(max_rss/2**20,2),
            "windows_peak_working_set_mib":round(peak_wset/2**20,2),
            "affinity_logical_ids":selected,"native_workers":4,
            "first_token_id":native["generated_token_ids"][0],
            "exit_code":code,
        })
        print(quant,"wall_s",rows[-1]["wall_seconds"],"rss_mib",rows[-1]["rss_peak_sampled_mib"],flush=True)
    out={
        "benchmark":"ONE run per GGUF variant, local Windows 4 logical CPU affinity, same 21-token prompt and one new token",
        "results":rows,
        "limits":["N=1 is NOT an acceptable p50/p95 or speed ratio certification",
                  "CPU affinity is not CPU quota and NOT actual Instabox",
                  "Concurrent host loads, cold/warm file cache and possible file paging can dominate wall time",
                  "Sampled Windows working set is not committed system memory nor total service RSS",
                  "Do not infer model-wide answer quality from first greedy token parity"],
    }
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print("PROBE_COMPLETED",OUT,flush=True)

if __name__=="__main__":
    main()
