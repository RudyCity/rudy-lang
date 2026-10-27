#!/usr/bin/env python3
"""A/B test GGUF file-backed mmap on its original volume vs Windows SSD temp.

Copies REAL model bytes. OS caching is not flushed or disabled. Reports model
load, process logical I/O, page faults and generation; does not claim raw disk
IO or continuous per-layer NVMe streaming.
"""
import argparse
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def measure(binary, model, env):
    command=[str(binary), "run-model", str(model), "--tiered", "--gpu-layers", "0",
             "--ctx", "512", "--max-tokens", "12", "--prompt",
             "Why is clean water important? Respond briefly."]
    start=time.perf_counter()
    res=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,
                       timeout=180,encoding="utf-8",errors="replace",check=False)
    elapsed=time.perf_counter()-start
    if res.returncode:
        raise RuntimeError("Inference failed:\n"+res.stdout+res.stderr)
    def get(pattern):
        m=re.search(pattern,res.stdout)
        return m.group(1) if m else "unknown"
    return dict(wall_s=round(elapsed,3),
                load_s=get(r"GGUF ready in ([\d.]+) s"),
                process_io_mib=get(r"Process I/O reads\s*:\s*([\d.]+) MiB"),
                page_faults=get(r"Process page faults\s*:\s*(\d+)"),
                process_peak_rss_mib=get(r"Peak process RSS:\s*([\d.]+) MiB"),
                generated=get(r"Generated Tokens\s*:\s*(\d+) sampled"))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    p.add_argument("--ssd-temp",default=None,help="directory on verified NVMe/SSD filesystem")
    a=p.parse_args()
    model=(ROOT/a.model).resolve()
    backend=(ROOT/"build/llama-edge-cpu/bin/Release/llama.dll").resolve()
    binary=(ROOT/"build/Release/rudy.exe").resolve()
    if not all(x.is_file() for x in (model,backend,binary)):
        raise SystemExit("Missing GGUF, Rudy binary or matching CPU llama.dll")
    osenv=os.environ.copy();osenv["RUDY_LLAMA_DLL"]=str(backend)
    if a.ssd_temp:
        base=Path(a.ssd_temp)
    else:
        base=Path(os.environ.get("TEMP") or tempfile.gettempdir())
    if not base.is_dir() or base.drive.lower().rstrip("\\")=="g:":
        raise SystemExit("Choose existing SSD temporary folder, not external HDD G:")
    print(f"Original GGUF: {model}, {model.stat().st_size:,} bytes",flush=True)
    with tempfile.TemporaryDirectory(prefix="rudy-ssd-ab-",dir=base) as td:
        target=Path(td)/model.name
        shutil.copy2(model,target)
        if target.stat().st_size!=model.stat().st_size:
            raise RuntimeError("Copy failed/incomplete")
        print(f"Copied identical bytes to SSD-targeted filesystem: {target}",flush=True)
        for label,path in (("original",model),("ssd_copy",target)):
            print(label,measure(binary,path,osenv),flush=True)
    print("PASS: two real model inferences; original and SSD copy; temp removed")
    print("NOTE: file cache warmness, OS physical disk I/O and page-in scheduling "
          "are not independently controlled/established.")

if __name__=="__main__":
    main()
