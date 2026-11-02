#!/usr/bin/env python3
"""R8-E7 official-*formula* PyTorch attention oracle with original GGUF weights.

Uses torch RMSNorm, upstream LFM3 rotate_half, full/partial RoPE, eager
causal GQA and head gates. The operations are translated from cached official
LiquidAI modeling_lfm3.py, but the weights are independently dequantized from
the original GGUF. This is NOT equivalent to loading the official BF16
model.safetensors, which is not present on the workstation.

Checks 2 tokens for global layer2 and SWA layer4 against the previously
frozen gguf.quants+NumPy oracle (independent numerical implementation).
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import gguf
import numpy as np
import torch
import torch.nn.functional as F
from gguf.quants import dequantize

MODEL=Path("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf")
REFERENCE=Path("docs/audits/2026-11-02-rudy-r8d2b-real-gguf-attention-layer{}-two-token-oracle.json")
OUT=Path("docs/audits/2026-11-02-rudy-r8e7-official-math-pytorch-gguf-attention-oracle.json")


def rms(x, gamma):
    # Official Lfm3RMSNorm computes float32 variance + eps, multiplies gamma.
    t=x.to(dtype=torch.float32)
    t=t*torch.rsqrt(t.pow(2).mean(-1,keepdim=True)+1e-5)
    return gamma*t


def rotary(x, pos, theta, partial):
    # Same zero-tail, full-dimension-frequency progression as official Lfm3RotaryEmbedding.
    freq=torch.arange(0,128,2,dtype=torch.float32)
    inv=(torch.tensor(float(theta),dtype=torch.float32)**(-freq/128.0))
    if partial: inv[32:]=0
    angles=torch.tensor(float(pos),dtype=torch.float32)*inv
    cos=torch.cat((angles,angles),dim=-1).cos()
    sin=torch.cat((angles,angles),dim=-1).sin()
    x1,x2=torch.chunk(x,2,dim=-1)
    rotated=torch.cat((-x2,x1),dim=-1)
    return x*cos+rotated*sin


def compute(layer,ts):
    pre=f32(ts[f"blk.{layer}.attn_norm.weight"])
    post=f32(ts[f"blk.{layer}.post_attention_norm.weight"])
    qscale=f32(ts[f"blk.{layer}.attn_q_norm.weight"])
    kscale=f32(ts[f"blk.{layer}.attn_k_norm.weight"])
    qweight=f32(ts[f"blk.{layer}.attn_q.weight"])
    kweight=f32(ts[f"blk.{layer}.attn_k.weight"])
    vweight=f32(ts[f"blk.{layer}.attn_v.weight"])
    gateweight=f32(ts[f"blk.{layer}.attn_gate.weight"])
    outweight=f32(ts[f"blk.{layer}.attn_output.weight"])
    emb=ts["token_embd.weight"]
    cached_keys=[]
    cached_values=[]
    got=[]
    for pos in (0,1):
        hidden=torch.from_numpy(np.asarray(dequantize(
            emb.data[pos],emb.tensor_type),dtype=np.float32).reshape(2048).copy())
        norm=rms(hidden,pre)
        q=rms((qweight @ norm).reshape(16,128),qscale)
        k=rms((kweight @ norm).reshape(4,128),kscale)
        v=(vweight @ norm).reshape(4,128)
        gate=torch.sigmoid(gateweight @ norm).reshape(16,1)
        partial=layer==2
        theta=1000000.0 if partial else 10000.0
        q=rotary(q,pos,theta,partial)
        k=rotary(k,pos,theta,partial)
        cached_keys.append(k)
        cached_values.append(v)
        keys=torch.stack(cached_keys,dim=0)[:,torch.arange(16)//4,:].permute(1,0,2)
        values=torch.stack(cached_values,dim=0)[:,torch.arange(16)//4,:].permute(1,0,2)
        scores=torch.sum(q.unsqueeze(1)*keys,dim=-1)/math.sqrt(128)
        probs=F.softmax(scores,dim=-1,dtype=torch.float32)
        context=torch.sum(probs.unsqueeze(-1)*values,dim=1)
        attended=(context*gate).reshape(2048)
        projected=outweight@attended
        residual=hidden+rms(projected,post)
        got.append(residual.detach().cpu().numpy().copy())
    return got


def f32(t):
    if int(t.tensor_type)==0:
        a=np.asarray(t.data,dtype=np.float32)
    else:
        a=np.asarray(dequantize(t.data,t.tensor_type),dtype=np.float32)
    return torch.from_numpy(np.array(a,copy=True))


def main():
    torch.set_num_threads(4)
    if MODEL.stat().st_size!=1099627808:
        raise ValueError("wrong GGUF model size")
    reader=gguf.GGUFReader(str(MODEL))
    ts={t.name:t for t in reader.tensors}
    reports=[]
    for layer in (2,4):
        actual=compute(layer,ts)
        reference=json.loads(Path(str(REFERENCE).format(layer)).read_text(encoding="utf-8"))
        for i,vec in enumerate(actual):
            expected=np.frombuffer(bytes.fromhex(reference[f"step{i}_residual_f32_hex"]),
                                   dtype="<f4")
            diff=np.abs(vec-expected)
            maxerr=float(diff.max())

            if not bool(np.all(diff<=2e-4*(1+np.abs(expected)))):
                worst=int(np.argmax(diff-2e-4*(1+np.abs(expected))))
                raise AssertionError(f"PyTorch official-formula layer={layer} token={i} "
                                     f"worst={worst} torch={vec[worst]} NumPy={expected[worst]} maxerr={maxerr}")
            rec={"layer":layer,"step":i,"max_abs_error":maxerr,
                 "torch_residual_l2":float(np.linalg.norm(vec.astype(np.float64))),
                 "reference_residual_l2":float(np.linalg.norm(expected.astype(np.float64)))}
            reports.append(rec)
            print("PASS",rec,flush=True)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps({
        "scope":"official-source math in standalone PyTorch with original GGUF weights; NOT official BF16 PyTorch checkpoint",
        "source_model":str(MODEL),"torch_version":torch.__version__,
        "comparison":"Existing independent GGUF/NumPy real isolated attention layer2/global and layer4/SWA",
        "records":reports,"all_pass":True
    },indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
