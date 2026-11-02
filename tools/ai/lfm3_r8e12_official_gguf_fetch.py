#!/usr/bin/env python3
"""R8-E12: safely retrieve pinned LiquidAI official GGUF variants for research.

Source SHA256 pins are exact official Hugging Face model-tree LFS OIDs
(recorded on 2026-11-02). Originals stay under ignored build/ directory.
No conversion from Q4. Supports byte-exact verified restart.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import shutil
import requests
import time

VARIANTS={
    "Q6_K":("LFM3-1.7B-Q6_K.gguf",1427638304,
            "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"),
    "Q8_0":("LFM3-1.7B-Q8_0.gguf",1846238496,
            "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6"),
}
ROOT=Path("build/lfm3_r8e12_official")
def sha(path):
    s=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):
            s.update(block)
    return s.hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--variant",required=True,choices=VARIANTS)
    args=p.parse_args()
    name,size,expected=VARIANTS[args.variant]
    ROOT.mkdir(parents=True,exist_ok=True)
    dest=ROOT/name
    partial=dest.with_name(dest.name+".partial")
    if dest.exists():
        if dest.stat().st_size!=size or sha(dest)!=expected:
            raise SystemExit("Existing official GGUF failed byte-for-byte SHA256; refusing overwrite")
        print("VERIFIED_ALREADY",args.variant,size,expected,flush=True)
        return
    start=partial.stat().st_size if partial.exists() else 0
    if start>size:
        raise SystemExit("Partial file too large")
    if start==size:
        digest=sha(partial)
        if digest!=expected:
            raise SystemExit(f"Checksum mismatch: observed {digest} authoritative {expected}")
        partial.replace(dest)
        print("VERIFIED",args.variant,size,expected,flush=True)
        return
    if shutil.disk_usage(ROOT).free<size-start+2*1024**3:
        raise SystemExit("Insufficient disk capacity")
    url=f"https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/{name}"
    head={"Range":f"bytes={start}-"} if start else {}
    with requests.get(url,stream=True,headers=head,timeout=(30,120)) as r:
        if r.status_code != (206 if start else 200):
            raise SystemExit(f"Unexpected download HTTP {r.status_code}")
        if start and not r.headers.get("Content-Range","").startswith(f"bytes {start}-"):
            raise SystemExit("Content-Range mismatch")
        length=int(r.headers.get("Content-Length","0"))
        if start+length!=size:
            raise SystemExit(f"Expected {size}, actual {start+length}")
        last=time.monotonic()
        written=start
        with partial.open("ab" if start else "wb") as f:
            for chunk in r.iter_content(8*1024*1024):
                if not chunk:continue
                f.write(chunk)
                written+=len(chunk)
                now=time.monotonic()
                if now-last>4:
                    print("DOWNLOAD",args.variant,round(written/size*100,1),"%",flush=True)
                    last=now
    if partial.stat().st_size!=size:
        raise SystemExit("Incomplete file")
    digest=sha(partial)
    if digest!=expected:
        raise SystemExit(f"SHA mismatch expected {expected} actual {digest}")
    partial.replace(dest)
    print("VERIFIED",args.variant,size,expected,flush=True)
if __name__=="__main__":
    main()
