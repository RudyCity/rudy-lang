#!/usr/bin/env python3
"""Strict real-weight 32B/70B GGUF certification runner.

FAIL-CLOSED: partial HTTP headers, model plans, synthetic weights and
one-shot mock output never count as certification. Real weights are needed.
Reports are reproducible and labeled with the true physical RAM available.
"""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def physical_ram_gib():
    if sys.platform != "win32":
        try:
            return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024 ** 3)
        except (ValueError, AttributeError):
            return None
    class MEM(ctypes.Structure):
        _fields_ = [("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong),
                    ("ullTotalPhys",ctypes.c_ulonglong),("ullAvailPhys",ctypes.c_ulonglong),
                    ("ullTotalPageFile",ctypes.c_ulonglong),("ullAvailPageFile",ctypes.c_ulonglong),
                    ("ullTotalVirtual",ctypes.c_ulonglong),("ullAvailVirtual",ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual",ctypes.c_ulonglong)]
    m=MEM();m.dwLength=ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        return None
    return round(m.ullTotalPhys/(1024**3),2)

def verify_gguf_file(path, family, min_gib):
    if not path.is_file():
        raise RuntimeError(f"REAL model GGUF missing: {path}; header samples are insufficient")
    size=path.stat().st_size
    if size < min_gib*(1024**3):
        raise RuntimeError(f"Model incomplete/too small for requested {family}: "
                           f"{size/(1024**3):.2f} GiB < {min_gib} GiB")
    with path.open("rb") as f:
        if f.read(4)!=b"GGUF":raise RuntimeError("Not a GGUF file")
    from gguf import GGUFReader
    reader=GGUFReader(str(path))
    if len(reader.tensors) < 500:
        raise RuntimeError(f"Only {len(reader.tensors)} tensors; suspicious for {family}")
    # GGUFReader creates an mmap and validates tensor references against EOF.
    if any(t.data_offset+t.n_bytes>size for t in reader.tensors):
        raise RuntimeError("GGUF tensor data exceeds EOF")
    field=reader.fields.get("general.architecture")
    arch=bytes(field.parts[-1]).decode("utf-8","replace") if field else "unknown"
    expected={"32B":"qwen2","70B":"llama"}[family]
    if arch!=expected:
        raise RuntimeError(f"Expected architecture {expected} for {family}, found {arch}")
    return {"architecture":arch,"tensor_count":len(reader.tensors),
            "file_gib":round(size/(1024**3),3)}

def run_rudy(binary, model, backend, gpu, ctx, tokens, timeout):
    env=os.environ.copy()
    env["RUDY_LLAMA_DLL"]=str(backend)
    args=[str(binary),"run-model",str(model),"--tiered","--gpu-layers",gpu,
          "--ctx",str(ctx),"--max-tokens",str(tokens),
          "--prompt","Briefly explain the importance of clean water."]
    t=time.perf_counter()
    p=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,env=env,
                     encoding="utf-8",errors="replace",timeout=timeout,check=False)
    duration=round(time.perf_counter()-t,2)
    output=p.stdout+"\n"+p.stderr
    match=re.search(r"Generated Tokens\s*:\s*(\d+) sampled tokens",p.stdout)
    n=int(match.group(1)) if match else 0
    if p.returncode or n<2 or "Status           : COMPLETED" not in output:
        raise RuntimeError(f"Native inference failed/empty ({duration}s, exit={p.returncode}, "
                           f"tokens={n}); stderr tail={p.stderr[-1200:]}")
    metrics={}
    for key,regex in (
        ("tokens",r"Generated Tokens\s*:\s*(\d+) sampled"),
        ("tokens_per_sec",r"Inference Speed\s*:\s*([\d.]+) tok/s"),
        ("rss_mib",r"Peak process RSS:\s*([\d.]+) MiB"),
        ("logical_read_mib",r"Process I/O reads\s*:\s*([\d.]+) MiB"),
        ("page_faults",r"Process page faults\s*:\s*(\d+)"),
        ("load_sec",r"GGUF ready in ([\d.]+) s"),
    ):
        m=re.search(regex,p.stdout)
        metrics[key]=float(m.group(1)) if m and "." in m.group(1) else int(m.group(1)) if m else None
    return {"pass":True,"wall_sec":duration,"gpu_layers":gpu,
            "context":ctx,"metrics":metrics,"backend":str(backend)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family",required=True,choices=["32B","70B"])
    p.add_argument("--model",required=True,help="path to COMPLETE GGUF weights, not Range sample")
    p.add_argument("--backend",default="build/llama-edge-cuda-ninja/bin/llama.dll")
    p.add_argument("--gpu-layers",default="auto")
    p.add_argument("--ctx",type=int,default=1024)
    p.add_argument("--max-tokens",type=int,default=32)
    p.add_argument("--timeout-sec",type=int,default=1800)
    p.add_argument("--device-ram-ceiling-gib",type=float,default=8,
                   help="true physical RAM must be <= this to claim low-device certification")
    p.add_argument("--sha256",default=None,help="verified publisher SHA256 checksum")
    p.add_argument("--report",default=None)
    a=p.parse_args()
    path=(ROOT/a.model).resolve()
    backend=(ROOT/a.backend).resolve()
    binary=(ROOT/"build/Release/rudy.exe").resolve()
    reportpath=Path(a.report) if a.report else ROOT/"build/reports"/f"edge-cert-{a.family}.json"
    if not reportpath.is_absolute():reportpath=ROOT/reportpath
    report={"family":a.family,"model":str(path),"backend":str(backend),
            "tested_at_utc":datetime.now(timezone.utc).isoformat(),
            "machine":{"platform":platform.platform(),"physical_ram_gib":physical_ram_gib()},
            "status":"NOT_CERTIFIED","reason":None,"inference":None}
    code=1
    try:
        if a.ctx<256 or a.max_tokens<2 or a.timeout_sec<=0:
            raise RuntimeError("Invalid context, token or timeout settings")
        # Minimum is deliberately low enough to include aggressive IQ2 variants
        # but rejects 1-MiB GGUF Range metadata samples and tiny model fixtures.
        report["weights"]=verify_gguf_file(path,a.family,6.0 if a.family=="32B" else 13.0)
        if a.sha256:
            digest=hashlib.sha256()
            with path.open("rb") as f:
                while chunk:=f.read(4*1024*1024):
                    digest.update(chunk)
            actual=digest.hexdigest()
            if actual.lower()!=a.sha256.lower():
                raise RuntimeError(f"SHA256 mismatch: {actual}")
            report["weights"]["sha256_verified"]=True
        else:
            report["weights"]["sha256_verified"]=False
        if not backend.is_file() or not binary.is_file():
            raise RuntimeError("Missing ABI-matched llama CUDA/CPU backend or built rudy.exe")
        report["inference"]=run_rudy(binary,path,backend,a.gpu_layers,a.ctx,
                                     a.max_tokens,a.timeout_sec)
        true_ram=report["machine"]["physical_ram_gib"]
        if true_ram is not None and true_ram<=a.device_ram_ceiling_gib:
            report["status"]="PASSED_ON_PHYSICALLY_SMALL_RAM_DEVICE"
        else:
            report["status"]="PASSED_INFERENCE_ONLY"
            report["reason"]=(
                f"Physical RAM is {true_ram} GiB; it is not a device within the requested "
                f"{a.device_ram_ceiling_gib} GiB limit. Job/Object planning limits "
                "do not establish physically small-device certification.")
        code=0
    except Exception as exc:
        report["status"]="NOT_CERTIFIED"
        report["reason"]=str(exc)
    finally:
        reportpath.parent.mkdir(parents=True,exist_ok=True)
        reportpath.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
        print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)
        print("Report:",reportpath,flush=True)
    return code

if __name__=="__main__":
    raise SystemExit(main())
