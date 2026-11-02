#!/usr/bin/env python3
"""Research-only official LiquidAI BF16 reference checkpoint acquisition.

Requires user-authorized local evaluation and independent review of the
LFM Open License v1.0 threshold for any commercial deployment.
Streams the exact pinned checkpoint outside Git with resumable range GET
and mandatory SHA256 verification (source HuggingFace Xet ETag).
Never copies to a repository tracked directory or publishes model weights.
"""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import time
import requests

SOURCE="https://huggingface.co/LiquidAI/LFM3-1.7B/resolve/main/model.safetensors"
EXPECTED_BYTES=3457635448
# Authoritative file hash from HF API tree model.safetensors lfs.oid.
# Xet CDN ETag is xetHash, NOT the SHA256 of the file bytes.
EXPECTED_SHA256="135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"
BLOCK=8*1024*1024

def sha256(path):
    hash=hashlib.sha256()
    with path.open("rb") as f:
        while chunk:=f.read(BLOCK):hash.update(chunk)
    return hash.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,
                   default=Path("build/lfm3_r8e8_official/model.safetensors"))
    a=p.parse_args()
    dst=a.output
    if any(x==".." for x in dst.parts):raise SystemExit("Unsafe path")
    if not str(dst.resolve()).lower().replace("\\","/").endswith(
            "/build/lfm3_r8e8_official/model.safetensors"):
        raise SystemExit("Refuse unexpected destination: only under build/")
    dst.parent.mkdir(parents=True,exist_ok=True)
    partial=dst.with_suffix(".safetensors.partial")
    if dst.exists():
        if dst.stat().st_size!=EXPECTED_BYTES or sha256(dst)!=EXPECTED_SHA256:
            raise SystemExit("Existing destination mismatch, refusing overwrite")
        print("Already verified official checkpoint",dst,flush=True)
        return
    if shutil.disk_usage(dst.parent).free < EXPECTED_BYTES*2:
        raise SystemExit("Insufficient free disk for safe checkpoint download")
    start=partial.stat().st_size if partial.exists() else 0
    if start>EXPECTED_BYTES:raise SystemExit("Invalid partial size")
    if start==EXPECTED_BYTES:
        digest=sha256(partial)
        if digest!=EXPECTED_SHA256:
            raise SystemExit("Complete partial SHA256 does not match authoritative LFS OID")
        partial.replace(dst)
        print("VERIFIED_BF16_CHECKPOINT_BYTES",EXPECTED_BYTES,flush=True)
        print("VERIFIED_SHA256",digest,flush=True)
        print("FILE",dst,flush=True)
        return
    headers={"Range":f"bytes={start}-"} if start else {}
    with requests.get(SOURCE,stream=True,timeout=(20,120),headers=headers) as r:
        if start and r.status_code!=206:
            raise SystemExit(f"Server refused resume: HTTP {r.status_code}")
        if not start and r.status_code!=200:
            raise SystemExit(f"HTTP {r.status_code}")
        if start:
            expected_range=f"bytes {start}-"
            if not r.headers.get("Content-Range","").startswith(expected_range):
                raise SystemExit("Content-Range mismatch")
        length=int(r.headers.get("Content-Length") or "0")
        if start+length!=EXPECTED_BYTES:
            raise SystemExit(f"Unexpected remote size {start+length}, expected {EXPECTED_BYTES}")
        last=time.monotonic()
        with partial.open("ab" if start else "wb") as out:
            total=start
            for chunk in r.iter_content(chunk_size=BLOCK):
                if not chunk:continue
                out.write(chunk)
                total+=len(chunk)
                now=time.monotonic()
                if now-last>5.0:
                    print(f"downloaded {total/1024**3:.3f}/{EXPECTED_BYTES/1024**3:.3f} GiB",flush=True)
                    last=now
    if partial.stat().st_size!=EXPECTED_BYTES:
        raise SystemExit("Incomplete checkpoint after download")
    digest=sha256(partial)
    if digest!=EXPECTED_SHA256:
        raise SystemExit(f"SHA256 mismatch! got={digest}, expected={EXPECTED_SHA256}")
    partial.replace(dst)
    print("VERIFIED_BF16_CHECKPOINT_BYTES",EXPECTED_BYTES,flush=True)
    print("VERIFIED_SHA256",digest,flush=True)
    print("FILE",dst,flush=True)

if __name__=="__main__":
    main()
