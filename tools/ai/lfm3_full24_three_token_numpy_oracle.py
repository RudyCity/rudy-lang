#!/usr/bin/env python3
"""Independent 3-token LFM3-1.7B full 24-layer GGUF NumPy oracle.

Read-only original GGUF; NONE of Rudy's native inference functions are used.
Token IDs 0,1 exercise non-zero ShortConv history, attention causal softmax,
partial/full RoPE, GQA, FFN, final RMSNorm and selected real tied-head logits.
This is GGUF math reconstruction, NOT an official LiquidAI PyTorch trace.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import gguf
import numpy as np
from gguf.quants import dequantize

MODEL = Path("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf")
OUT = Path("docs/audits/2026-11-02-rudy-r8e6-full24-three-token-gguf-numpy-oracle.json")
D = 2048


def get_f32(t):
    if int(t.tensor_type) == 0:
        return np.asarray(t.data, dtype=np.float32)
    return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)


def rms(x, gamma):
    xx = np.asarray(x, dtype=np.float64)
    inv = np.float32(1.0/math.sqrt(float(np.mean(xx*xx))+1e-5))
    return (np.asarray(x, dtype=np.float32)*inv*gamma).astype(np.float32)


def matvec(t, x):
    w=get_f32(t)
    if w.ndim!=2 or w.shape[1]!=len(x):
        raise ValueError(f"GGUF orientation mismatch: {t.name} {w.shape}")
    return np.einsum("ij,j->i",w,np.asarray(x,dtype=np.float32),
                     dtype=np.float64).astype(np.float32)


def rope(v, t, theta, partial):
    out=np.array(v,dtype=np.float32,copy=True)
    pairs=32 if partial else 64
    for j in range(pairs):
        angle=t*theta**(-2*j/128.0)
        co,si=np.float32(math.cos(angle)),np.float32(math.sin(angle))
        left=out[:,j].copy()
        right=out[:,j+64].copy()
        out[:,j]=np.asarray(left*co-right*si,dtype=np.float32)
        out[:,j+64]=np.asarray(left*si+right*co,dtype=np.float32)
    return out


def stats(v):
    v=np.asarray(v,dtype=np.float32)
    return {"l2":float(np.linalg.norm(v.astype(np.float64))),
            "first8":[float(z) for z in v[:8]],
            "sha256":hashlib.sha256(v.astype("<f4").tobytes()).hexdigest()}


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--output",type=Path,default=OUT)
    opts=arg.parse_args()
    began=time.monotonic()
    if MODEL.stat().st_size!=1099627808:
        raise ValueError("Model bytes differ from previously verified original")
    ts={t.name:t for t in gguf.GGUFReader(str(MODEL)).tensors}
    def t(n):return ts[n]
    def w(n):return get_f32(t(n))
    emb=t("token_embd.weight")
    embeddings=[np.asarray(dequantize(emb.data[i],emb.tensor_type),
                            dtype=np.float32).reshape(D) for i in (0,1,2)]
    states={}  # layer -> post-gating convolution history or QK attention history
    outputs=[]
    for step,hidden in enumerate(embeddings):
        hidden=hidden.copy()
        layer_stats=[]
        for layer in range(24):
            key=f"blk.{layer}"
            conv=layer==0 or layer%2==1
            x=rms(hidden,w(key+".attn_norm.weight"))
            if conv:
                bcx=matvec(t(key+".shortconv.in_proj.weight"),x)
                B,C,X=np.split(bcx,3)
                U=np.asarray(B*X,dtype=np.float32)
                old=states.get(layer,[])
                hist=(old+[U.copy()])[-7:]
                states[layer]=hist
                kernels=w(key+".shortconv.conv.weight")
                if kernels.shape!=(D,7):raise ValueError("Unexpected conv weight shape")
                # Exactly the previous zero-padded 7-entry causal width.
                slots=[np.zeros(D,dtype=np.float32) for _ in range(7-len(hist))]+hist
                vv=np.zeros(D,dtype=np.float32)
                for j in range(7):
                    vv=np.asarray(vv+np.asarray(slots[j]*kernels[:,j],dtype=np.float32),
                                  dtype=np.float32)
                gated=np.asarray(C*vv,dtype=np.float32)
                proj=matvec(t(key+".shortconv.out_proj.weight"),gated)
            else:
                Q=matvec(t(key+".attn_q.weight"),x).reshape(16,128)
                K=matvec(t(key+".attn_k.weight"),x).reshape(4,128)
                V=matvec(t(key+".attn_v.weight"),x).reshape(4,128)
                G=matvec(t(key+".attn_gate.weight"),x)
                qscale=w(key+".attn_q_norm.weight")
                kscale=w(key+".attn_k_norm.weight")
                Q=np.stack([rms(h,qscale) for h in Q])
                K=np.stack([rms(h,kscale) for h in K])
                swa=layer%4==0
                Q=rope(Q,step,10000.0 if swa else 1000000.0,
                       partial=not swa)
                K=rope(K,step,10000.0 if swa else 1000000.0,
                       partial=not swa)
                hist=states.get(layer,[])
                hist=(hist+[(K.copy(),V.copy())])[-(256 if swa else 262144):]
                states[layer]=hist
                context=np.zeros((16,128),dtype=np.float32)
                for h in range(16):
                    kh=h//4
                    scores=np.array([
                        np.sum(Q[h].astype(np.float64)*pk[kh].astype(np.float64))/
                        math.sqrt(128) for pk,pv in hist],dtype=np.float64)
                    scores=np.exp(scores-np.max(scores))
                    denom=np.sum(scores,dtype=np.float64)
                    gate=1/(1+math.exp(-float(G[h])))
                    weighted=np.zeros(128,dtype=np.float64)
                    for prob,(pk,pv) in zip(scores,hist):
                        weighted+=prob*pv[kh].astype(np.float64)
                    context[h]=np.asarray(gate*weighted/denom,dtype=np.float32)
                proj=matvec(t(key+".attn_output.weight"),context.reshape(D))
            hidden=np.asarray(hidden+rms(proj,w(key+".post_attention_norm.weight")),
                              dtype=np.float32)
            x=rms(hidden,w(key+".ffn_norm.weight"))
            gate=matvec(t(key+".ffn_gate.weight"),x)
            up=matvec(t(key+".ffn_up.weight"),x)
            silu=np.asarray(gate.astype(np.float64)/
                    (1+np.exp(-gate.astype(np.float64))),dtype=np.float32)
            v=np.asarray(silu*up,dtype=np.float32)
            down=matvec(t(key+".ffn_down.weight"),v)
            hidden=np.asarray(hidden+rms(down,w(key+".post_ffw_norm.weight")),
                              dtype=np.float32)
            if not np.isfinite(hidden).all():raise ValueError(f"NaN at layer {layer}")
            item={"layer":layer,"kind":"conv" if conv else ("swa" if layer%4==0 else "global"),
                  "output":stats(hidden)}
            layer_stats.append(item)
            print(f"step {step} layer {layer:02d} {item['kind']}: L2={item['output']['l2']:.9g}",flush=True)
        final=rms(hidden,w("output_norm.weight"))
        logits={}
        for token_id in (0,1,124900):
            wr=np.asarray(dequantize(emb.data[token_id],emb.tensor_type),dtype=np.float32).reshape(D)
            val=np.sum(final.astype(np.float64)*wr.astype(np.float64))
            logits[str(token_id)]=float(np.float32(val))
        outputs.append({"token":step,"input_token_id":step,"layers":layer_stats,
                        "last":stats(hidden),"final":stats(final),"logits":logits})
        print(f"STEP {step}: FINAL_L2={stats(final)['l2']:.9g} LOGIT_0={logits['0']:.9g} LOGIT_1={logits['1']:.9g}",flush=True)
    record={"reference":"Independent NumPy + gguf.quants full 24-layer causal 3-token reconstruction",
            "source":str(MODEL),"source_bytes":MODEL.stat().st_size,
            "prompt_token_ids":[0,1,2],"steps":outputs,
            "elapsed_seconds":time.monotonic()-began,
            "scope_note":"NOT an official LiquidAI PyTorch reference; not full-vocabulary 2nd-token argmax; numeric GGUF-only test"}
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    opts.output.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print("Wrote",opts.output,flush=True)

if __name__=="__main__":
    main()
