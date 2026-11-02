#!/usr/bin/env python3
"""R8-E12 independent GGUF 21-token causal NumPy oracle for Q6_K/Q8_0.

Reuse the already certified layer-major NumPy equations (R8-E11), switch
ONLY the immutable GGUF model, and verify original LiquidAI LFS SHA256.
Always keep raw 24*2048 layer vectors under Git-ignored build/.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits

MODELS={
    "Q6_K":("LFM3-1.7B-Q6_K.gguf",1427638304,
          "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"),
    "Q8_0":("LFM3-1.7B-Q8_0.gguf",1846238496,
          "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6"),
}
CHAT=Path("docs/audits/2026-11-02-rudy-r8e7-upstream-jinja-chat-oracle.json")
ORACLE=Path("tools/ai/lfm3_r8e11_independent_numpy_prefill.py")

def sha256(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):digest.update(chunk)
    return digest.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--variant",choices=MODELS,required=True)
    a=p.parse_args()
    filename,size,expected=MODELS[a.variant]
    path=Path("build/lfm3_r8e12_official")/filename
    if not path.is_file() or path.stat().st_size!=size or sha256(path)!=expected:
        raise RuntimeError("Cannot use high-precision candidate without official LFS SHA256")
    case=next(x for x in json.loads(CHAT.read_text(encoding="utf8"))["cases"] if x["name"]=="math_id")
    ids=case["token_ids"]
    if len(ids)!=21:raise ValueError("Official prompt Jinja changed")
    spec=importlib.util.spec_from_file_location("independent_gguf_numpy",ORACLE)
    oracle=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    oracle.MODEL=path
    t=time.monotonic()
    with threadpool_limits(limits=4):
        vectors,layer_stats,logits=oracle.run_case(ids)
    if vectors.shape!=(24,2048) or not np.isfinite(vectors).all():
        raise RuntimeError("Invalid all-layer independent reconstruction")
    vector_path=Path(f"build/lfm3_r8e12_math_numpy_{a.variant.lower()}_24x2048.f32")
    vector_path.parent.mkdir(parents=True,exist_ok=True)
    vectors.astype("<f4").tofile(vector_path)
    report={
        "variant":a.variant,"source":"independent NumPy GGUF+gguf.quants 21-token R8-E11 full model oracle",
        "verified_liquidai_lfs_sha256":expected,
        "bytes":size,"input_token_ids":ids,
        "layers":layer_stats,
        "logits":logits,
        "best_of_two_873_24359":max((873,24359),key=lambda i:logits[str(i)]),
        "last_prompt_layer_vectors_sha256":hashlib.sha256(vectors.astype("<f4").tobytes()).hexdigest(),
        "elapsed_seconds":time.monotonic()-t,
        "notes":"Independent GGUF numerical reconstruction, not true official BF16 weights; both activation and small report are research-only.",
    }
    out=Path(f"docs/audits/2026-11-02-rudy-r8e12-{a.variant.lower()}-independent-math21-reference.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("PASS",a.variant,"source_sha",expected,
          "candidate_scores",logits,"seconds",round(report["elapsed_seconds"],2),flush=True)
if __name__=="__main__":
    main()
