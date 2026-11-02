#!/usr/bin/env python3
"""Independent NumPy + GGUF streaming full-vocabulary greedy top-1 oracle.

Reads the final-normalized F32 vector from independently evaluated 24 LFM3
layers, not Rudy output. Processes 128k Q6_K tied-head rows in chunks.
No native Rudy imports and no giant 128k x 2k float matrix allocation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import gguf
import numpy as np
from gguf.quants import dequantize

MODEL=Path("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf")
REF=Path("docs/audits/2026-11-02-rudy-r8d3-full24-token0-independent-oracle.json")
OUTPUT=Path("docs/audits/2026-11-02-rudy-r8e1-full-vocab-greedy-token0-oracle.json")

def main():
    reference=json.loads(REF.read_text(encoding="utf-8"))
    final_hex=reference.get("final_normed_f32_le_hex")
    if not final_hex or len(final_hex)!=2048*4*2:
        raise ValueError("Missing independently evaluated final-normalized F32 vector")
    norm=np.frombuffer(bytes.fromhex(final_hex),dtype="<f4").astype(np.float64)
    gg=gguf.GGUFReader(str(MODEL))
    emb=next((t for t in gg.tensors if t.name=="token_embd.weight"),None)
    if emb is None or int(emb.tensor_type)!=14 or emb.data.shape[0]!=128000:
        raise ValueError("Q6_K tied head contract mismatch")
    best_token=None
    best_score=None
    best_10=[]
    processed=0
    for start in range(0,128000,256):
        n=min(256,128000-start)
        block=np.asarray(dequantize(emb.data[start:start+n],emb.tensor_type),dtype=np.float32)
        if block.shape!=(n,2048):
            raise ValueError(f"Incorrect Q6_K row shape {block.shape}")
        scores=np.einsum("ij,j->i",block,norm,dtype=np.float64).astype(np.float32)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite score")
        for i,score in enumerate(scores):
            token=start+i
            score=float(score)
            if best_score is None or score>best_score:
                best_score=score
                best_token=token
        best_10.extend((float(scores[i]),start+i) for i in np.argpartition(scores,-min(10,n))[-min(10,n):])
        best_10=sorted(best_10,key=lambda x:(-x[0],x[1]))[:10]
        processed+=n
        if processed%32768==0:
            print(f"scanned={processed} best_token={best_token} score={best_score:.8f}",flush=True)
    result={
       "reference":"Independent gguf.quants + numpy float64 accumulation -> F32 over 128000 tied GGUF embedding rows",
       "model_path":str(MODEL),
       "model_size_bytes":MODEL.stat().st_size,
       "source_final_norm_sha256":hashlib.sha256(norm.astype("<f4").tobytes()).hexdigest(),
       "vocab_size":128000,
       "best_token_id":int(best_token),
       "best_logit_f32":best_score,
       "top10":[{"token_id":int(i),"logit_f32":float(s)} for s,i in best_10],
       "scope":"1 input token 0; not yet a natural language prompt or official PyTorch greedy trace",
    }
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(f"PASS: full-vocab top1={best_token} logit={best_score:.8f}",flush=True)

if __name__=="__main__":
    main()
