"""Frozen Q15 real Wqkv differentiable attention oracle (layer 21, head 0).

We intentionally freeze V, so any loss reduction requires gradients
through Q/K -> RoPE -> QK scores -> row-wise softmax -> weighted V.
The trainable QKV LoRA belongs to actual layer21, rank8 alpha16.

The target is *synthetic numeric perturbation*, not a real class label.
Python only freezes pretrained tensors and computes immutable oracle.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA

def make(source,out):
    source=Path(source);out=Path(out)
    if out.exists():raise FileExistsError("RML04_QK_GRAD_ORACLE_ALREADY_EXISTS")
    base=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")
    if checksum(base)!=CHECKPOINT_SHA:raise ValueError("RML04_BASE_MODEL_DRIFT")
    f=load_file(str(source))
    from safetensors import safe_open
    with safe_open(str(base),framework="pt",device="cpu") as model:
        w=model.get_tensor("encoder.layers.21.attn.Wqkv.weight").float().T.contiguous()
    selector={}
    for name,block in (("q",0),("k",384)):
        x=torch.zeros((1152,64),dtype=torch.float32)
        x[block:block+64,:]=torch.eye(64)
        selector[name]=x
    x=f["trace.layer20"].float()
    norm_w=f["layer21.attnorm.weight"].float()
    norm=torch.nn.functional.layer_norm(x,(384,),norm_w,None,1e-5)
    qkv=norm @ w
    rope=f["layer21.rope.matrix"].float()
    q=((qkv@selector["q"]).reshape(1,128)@rope).reshape(2,64)
    k=((qkv@selector["k"]).reshape(1,128)@rope).reshape(2,64)
    v=(norm @ f["layer21.v.head0"]).float()
    attention=torch.nn.functional.scaled_dot_product_attention(q,k,v)
    perturb=.055*torch.sin(torch.arange(128,dtype=torch.float32).reshape(2,64)*.21)
    tensors={
      "input":x.contiguous(),
      "attnorm.weight":norm_w.contiguous(),
      "Wqkv.weight":w.contiguous(),
      "select.q":selector["q"],
      "select.k":selector["k"],
      "rope":rope.contiguous(),
      "fixed.v":v.contiguous(),
      "oracle.attention":attention.contiguous(),
      "synthetic.target":(attention+perturb).contiguous(),
    }
    out.parent.mkdir(parents=True,exist_ok=True)
    save_file(tensors,str(out))
    report={
        "schema":"rudy.rml04.q15-pretrained-qk-softmax-gradient.v1",
        "original_model_sha256":CHECKPOINT_SHA,
        "fixture_sha256":checksum(out),
        "layer":21,"head":0,"trainable":"Q15 original Wqkv LoRA rank8 alpha16",
        "frozen_value_path":True,
        "no_q15_test_or_dev_data":True,
        "numerical_reference_is_independent_pytorch":True,
        "synthetic_target_loss_only":True,
        "full_supervised_q15_training_complete":False,
        "production_approved":False,
    }
    with out.with_suffix(".manifest.local.json").open("x",encoding="utf-8") as out_meta:
        json.dump(report,out_meta,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",required=True)
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    make(args.source,args.out)
