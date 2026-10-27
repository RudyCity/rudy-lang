#!/usr/bin/env python3
"""Inspect authentic GGUF metadata from the first bytes of a model.

This tool NEVER opens full model weights and NEVER claims inference readiness.
Useful for cheaply checking layer architecture before deciding whether to
download a 10-40 GB model. Header samples may be truncated mid-tokenizer.
"""
import argparse
import struct
from pathlib import Path

SCALARS = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"B",10:"Q",11:"q",12:"d"}

class NeedMore(Exception):
    pass

class Reader:
    def __init__(self, path):
        self.data = Path(path).read_bytes()
        self.pos = 0
    def get(self,n):
        if n<0 or self.pos+n>len(self.data): raise NeedMore()
        a=self.data[self.pos:self.pos+n];self.pos+=n;return a
    def u32(self):return struct.unpack("<I",self.get(4))[0]
    def u64(self):return struct.unpack("<Q",self.get(8))[0]
    def string(self):
        n=self.u64()
        if n>100_000_000: raise ValueError("Unreasonable metadata string")
        return self.get(n).decode("utf-8","replace")
    def value(self,t):
        if t==8:return self.string()
        if t==9:
            scalar=self.u32();count=self.u64()
            if count>2_000_000:raise ValueError("Unreasonable GGUF array length")
            if scalar in SCALARS:
                size=struct.calcsize("<"+SCALARS[scalar])
                self.get(count*size)
            elif scalar==8:
                for _ in range(count):self.string()
            else:raise ValueError("Unsupported nested GGUF array type")
            return f"array({scalar},len={count})"
        if t in SCALARS:return struct.unpack("<"+SCALARS[t],self.get(struct.calcsize("<"+SCALARS[t])))[0]
        raise ValueError(f"Unsupported type {t}")

def read_meta(path):
    r=Reader(path)
    if r.get(4)!=b"GGUF":raise ValueError("Not a GGUF header")
    v=r.u32()
    if not 2<=v<=3:raise ValueError(f"Unsupported GGUF version {v}")
    tensors=r.u64();nk=r.u64()
    if nk>200_000 or tensors>2_000_000:raise ValueError("Header counts unrealistic")
    meta={}
    complete=True
    for _ in range(nk):
        try:
            key=r.string();t=r.u32();meta[key]=r.value(t)
        except NeedMore:
            complete=False
            break
    return v,tensors,nk,meta,complete

def main():
    p=argparse.ArgumentParser()
    p.add_argument("header",help="local GGUF file or partial first bytes (from HTTP Range)")
    p.add_argument("--declared-size-gb",type=float,default=0.0,
                   help="size of complete file in decimal GB from publisher, never inferred from partial header")
    p.add_argument("--ram-gib",type=float,default=8)
    p.add_argument("--vram-gib",type=float,default=6)
    p.add_argument("--ctx",type=int,default=1024)
    a=p.parse_args()
    v,nt,nk,m,complete=read_meta(a.header)
    arch=m.get("general.architecture","unknown")
    layers=m.get(f"{arch}.block_count",0)
    emb=m.get(f"{arch}.embedding_length",0)
    heads=m.get(f"{arch}.attention.head_count",0)
    kvheads=m.get(f"{arch}.attention.head_count_kv",0)
    print(f"GGUF version={v}, architecture={arch}, declared tensors={nt}, metadata keys={nk}")
    print(f"Metadata status: {'complete' if complete else 'TRUNCATED partial header'}; parsed keys={len(m)}")
    print(f"Blocks={layers} embedding={emb} attention heads={heads} kv heads={kvheads}")
    print(f"Declared complete weights={a.declared_size_gb:.2f} GB (publisher supplied; NOT locally loaded)")
    weights=a.declared_size_gb*1e9/(1024**3)
    kv=4*layers*emb*a.ctx/(1024**3) if layers and emb else None
    print(f"Context={a.ctx} tokens; FP16 KV upper-width proxy={kv:.2f} GiB" if kv is not None else "KV proxy unavailable")
    if a.declared_size_gb:
        print(f"Approx weights={weights:.2f} GiB; available RAM+VRAM={a.ram_gib+a.vram_gib:.2f} GiB")
        if weights>a.ram_gib+a.vram_gib:
            print("WEIGHTS ALONE EXCEED RAM+VRAM: requires OS paging/lazy I/O or more memory; high latency likely")
        else:
            print("Weights may fit RAM+VRAM; scratch, KV, backend support, paging and OS reserves still unverified")
    print("METADATA ONLY: no model inference, architecture execution, CUDA offload or NVMe throughput verified")

if __name__=="__main__":
    main()
