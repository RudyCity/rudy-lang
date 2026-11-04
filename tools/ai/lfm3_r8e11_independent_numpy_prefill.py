#!/usr/bin/env python3
"""R8-E11 independent all-21-token, all-24-layer GGUF + NumPy oracle.

This is a whole-sequence per-layer (rather than token-major) reconstruction:
dequantize each GGUF tensor ONCE per layer and perform vectorized F64 dot
accumulation for 21 token states. Attention and ShortConv strictly causal.
No calls to Rudy C kernels or BF16 upstream model code. Keeps weights bounded
to one operator at a time. Output only last-token 24x2048 F32 vectors in
ignored build/; small fingerprint/metrics in the audited JSON.

Confirm with independently frozen R8-E6 3-token oracle in --case probe3.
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
from threadpoolctl import threadpool_limits

MODEL=Path("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf")
CHAT=Path("docs/audits/2026-11-02-rudy-r8e7-upstream-jinja-chat-oracle.json")
OUT=Path("docs/audits/2026-11-02-rudy-r8e11-math-independent-gguf-numpy.json")
VECTOR=Path("build/lfm3_r8e11_math_gguf_numpy_24x2048.f32")
DIM=2048
RMS_EPS=1e-5

def f32(t):
    return np.asarray(t.data if int(t.tensor_type)==0 else
                      dequantize(t.data,t.tensor_type),dtype=np.float32)

def rms(x,scale):
    val=np.asarray(x,dtype=np.float64)
    sq=np.mean(val*val,axis=-1,keepdims=True)
    inv=(1.0/np.sqrt(sq+RMS_EPS)).astype(np.float32)
    return (np.asarray(x,dtype=np.float32)*inv*scale).astype(np.float32)

def batch_dot(t,x):
    w=f32(t)
    if w.ndim!=2 or w.shape[1]!=x.shape[-1]:
        raise ValueError(f"Tensor orientation mismatch: {t.name}: {w.shape} vs {x.shape}")
    # Independent F64 inner-product oracle, round each GEMV output to F32
    y=np.matmul(x.astype(np.float64),w.astype(np.float64).T)
    return np.asarray(y,dtype=np.float32)

def rope(x,theta,partial):
    # [sequence, heads, 128] with real position IDs 0..S-1.
    out=x.copy()
    pairs=32 if partial else 64
    for p in range(out.shape[0]):
        for j in range(pairs):
            angle=p*theta**(-2*j/128.0)
            co=np.float32(math.cos(angle));si=np.float32(math.sin(angle))
            left=x[p,:,j]
            right=x[p,:,j+64]
            out[p,:,j]=np.asarray(left*co-right*si,dtype=np.float32)
            out[p,:,j+64]=np.asarray(left*si+right*co,dtype=np.float32)
    return out

def sigmoid(z):
    v=np.asarray(z,dtype=np.float64)
    return np.asarray(1/(1+np.exp(-v)),dtype=np.float32)

def conv_layer(x,t,w,key):
    projections=batch_dot(t(key+".shortconv.in_proj.weight"),x)
    b,c,v=np.split(projections,3,axis=1)
    u=np.asarray(b*v,dtype=np.float32)
    kernels=w(key+".shortconv.conv.weight")
    if kernels.shape!=(DIM,7):
        raise ValueError(f"Wrong convolution dimensions {kernels.shape}")
    seq=len(x)
    conv=np.zeros((seq,DIM),dtype=np.float32)
    for step in range(seq):
        # GGUF causal conv input sequence width=7. Newest input at index6.
        for tap in range(7):
            input_pos=step-6+tap
            if input_pos>=0:
                conv[step]=np.asarray(conv[step]+np.asarray(
                    u[input_pos]*kernels[:,tap],dtype=np.float32),dtype=np.float32)
    gated=np.asarray(c*conv,dtype=np.float32)
    return batch_dot(t(key+".shortconv.out_proj.weight"),gated)

def attn_layer(x,t,w,key,layer):
    s=len(x)
    q=batch_dot(t(key+".attn_q.weight"),x).reshape(s,16,128)
    k=batch_dot(t(key+".attn_k.weight"),x).reshape(s,4,128)
    v=batch_dot(t(key+".attn_v.weight"),x).reshape(s,4,128)
    gates=batch_dot(t(key+".attn_gate.weight"),x).reshape(s,16)
    q=rms(q,w(key+".attn_q_norm.weight"))
    k=rms(k,w(key+".attn_k_norm.weight"))
    swa=layer%4==0
    theta=10000. if swa else 1000000.
    q=rope(q,theta,not swa)
    k=rope(k,theta,not swa)
    context=np.zeros((s,16,128),dtype=np.float32)
    for pos in range(s):
        start=max(0,pos-255) if swa else 0
        for head in range(16):
            kv=head//4
            scores=np.einsum("ij,j->i",
                k[start:pos+1,kv].astype(np.float64),
                q[pos,head].astype(np.float64))
            scores=scores/math.sqrt(128.)
            weights=np.exp(scores-np.max(scores))
            denom=np.sum(weights,dtype=np.float64)
            if not np.isfinite(denom) or denom<=0:
                raise ValueError("Invalid causal softmax")
            out=np.einsum("i,ij->j",weights,
                           v[start:pos+1,kv].astype(np.float64))/denom
            context[pos,head]=np.asarray(out,dtype=np.float32)*sigmoid(gates[pos,head])
    return batch_dot(t(key+".attn_output.weight"),context.reshape(s,DIM))

def run_case(ids, probe_ids=None):
    if MODEL.stat().st_size not in (1099627808,1427638304,1846238496):
        raise ValueError("GGUF size differs from verified LiquidAI variants")
    ts={x.name:x for x in gguf.GGUFReader(str(MODEL)).tensors}
    def t(n): return ts[n]
    def w(n): return f32(t(n))
    emb=t("token_embd.weight")
    hidden=np.stack([np.asarray(dequantize(emb.data[i],emb.tensor_type),
            dtype=np.float32).reshape(DIM) for i in ids])
    vectors=np.empty((24,DIM),dtype=np.float32)
    per_layer=[]
    for layer in range(24):
        key=f"blk.{layer}"
        pre=rms(hidden,w(key+".attn_norm.weight"))
        conv=layer==0 or layer%2==1
        proj=conv_layer(pre,t,w,key) if conv else attn_layer(pre,t,w,key,layer)
        hidden=np.asarray(hidden+rms(proj,w(key+".post_attention_norm.weight")),
                          dtype=np.float32)
        ffinput=rms(hidden,w(key+".ffn_norm.weight"))
        gate=batch_dot(t(key+".ffn_gate.weight"),ffinput)
        up=batch_dot(t(key+".ffn_up.weight"),ffinput)
        silu=np.asarray(gate.astype(np.float64)/
                    (1+np.exp(-gate.astype(np.float64))),dtype=np.float32)
        gated=np.asarray(silu*up,dtype=np.float32)
        down=batch_dot(t(key+".ffn_down.weight"),gated)
        hidden=np.asarray(hidden+rms(down,w(key+".post_ffw_norm.weight")),
                          dtype=np.float32)
        if not np.isfinite(hidden).all():raise ValueError(f"NaN at layer {layer}")
        vectors[layer]=hidden[-1]
        n=float(np.linalg.norm(hidden[-1].astype(np.float64)))
        per_layer.append({"layer":layer,"l2":n,
                          "last_sha256":hashlib.sha256(
                              vectors[layer].astype("<f4").tobytes()).hexdigest()})
        print(f"layer {layer:02d}/23 L2={n:.9g}",flush=True)
    final=rms(hidden[-1],w("output_norm.weight"))
    logits={}
    if probe_ids is None:
        probe_ids=[873,24359,124900]
    for idx in probe_ids:
        row=np.asarray(dequantize(emb.data[idx],emb.tensor_type),
                       dtype=np.float32).reshape(DIM)
        logits[str(idx)]=float(np.float32(np.sum(
            final.astype(np.float64)*row.astype(np.float64))))
    return vectors,per_layer,logits

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--case",choices=["math_id","probe3"],default="math_id")
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--vectors",type=Path,default=VECTOR)
    a=p.parse_args()
    if "build" not in a.vectors.parts:
        raise ValueError("Full vectors must stay under ignored build/")
    case=next(x for x in json.loads(CHAT.read_text(encoding="utf8"))["cases"]
              if x["name"]=="math_id")
    ids=list(case["token_ids"]) if a.case=="math_id" else [0,1,2]
    started=time.monotonic()
    with threadpool_limits(limits=4):
        vectors,norms,logits=run_case(ids)
    a.vectors.parent.mkdir(parents=True,exist_ok=True)
    vectors.astype("<f4").tofile(a.vectors)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    report={
        "source":"Independent GGUF+NumPy batch-prefill F64 GEMV, original GGUF",
        "model_path":str(MODEL),"model_size":MODEL.stat().st_size,
        "case":a.case,"tokens":len(ids),"token_ids_sha256":hashlib.sha256(
            np.asarray(ids,dtype="<u8").tobytes()).hexdigest(),
        "layer_outputs":norms,"logits_gguf_candidates":logits,
        "last_prompt_layer_vectors_sha256":hashlib.sha256(
            vectors.astype("<f4").tobytes()).hexdigest(),
        "elapsed_seconds":time.monotonic()-started,
        "vector_binary":str(a.vectors),
        "limits":"This is independent NumPy GGUF math, not upstream LiquidAI BF16 model. Raw F32 vectors are only under ignored build.",
    }
    a.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("INDEPENDENT_ORACLE_PASS",len(ids),"tokens, 24x2048, logits",logits,flush=True)

if __name__=="__main__":
    main()
