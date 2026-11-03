"""Frozen REAL Q15 last-four-layer SunGuard classification LoRA fixture.

22-layer original Q15 v5, only layers 18..21 train LoRA and all 11 heads
remain frozen. Input to layer18 is original frozen layer17 hidden state.
Two-token synthetic math logits target, no corpus, no human gold.

The native Rudy program must execute ALL four blocks and differentiate
SunGuard verdict head loss through their Q/K/V, RoPE, attention and FFN.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA

def freeze(trace,weights,out):
    trace=Path(trace);weights=Path(weights);out=Path(out)
    if out.exists():raise FileExistsError("RML04_FOUR_LAYER_FIXTURE_ALREADY_FROZEN")
    base=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")
    if checksum(base)!=CHECKPOINT_SHA:raise ValueError("RML04_PARENT_CHECKPOINT_CHANGED")
    d=load_file(str(trace));w=load_file(str(weights))
    data={
        "input.layer17":d["trace.layer17"].contiguous(),
        "original.finalnorm.weight":d["final.weight"].contiguous(),
        "pool":torch.tensor([[.5,.5]],dtype=torch.float32),
        "head.verdict.weight":d["head.sunguard__verdict.weight"].contiguous(),
        "head.verdict.bias":d["head.sunguard__verdict.bias"].contiguous(),
        "oracle.verdict":d["head.sunguard__verdict.oracle"].contiguous(),
        "target.synthetic_verdict":(d["head.sunguard__verdict.oracle"]+
             torch.tensor([[.05,-.03,.04]],dtype=torch.float32)).contiguous(),
    }
    for i in range(18,22):
        p=f"layer{i}."
        for name,source in (
            ("attnorm.weight","attnorm.weight"),
            ("mlpnorm.weight","mlpnorm.weight"),
            ("mlpin.weight","mlpin.weight"),
            ("mlpgate.weight","mlpgate.weight"),
            ("mlpout.weight","mlpout.weight"),
            ("rope.matrix","rope.matrix"),
        ):
            data[p+name]=d[p+source].contiguous()
        for name,mod in (("qkv","Wqkv"),("wo","Wo")):
            data[p+"base."+name]=w[p+mod+".weight"].contiguous()
    for h in range(6):
        scatter=torch.zeros((64,384),dtype=torch.float32)
        scatter[:,h*64:h*64+64]=torch.eye(64)
        data[f"scatter.head{h}"]=scatter
        for group,n in (("q",0),("k",1),("v",2)):
            s=torch.zeros((1152,64),dtype=torch.float32)
            s[n*384+h*64:n*384+h*64+64,:]=torch.eye(64)
            data[f"select.{group}.head{h}"]=s
    out.parent.mkdir(parents=True,exist_ok=True)
    save_file(data,str(out))
    info={
       "schema":"rudy.rml04.native-four-pretrained-layers-from-sunguard-head.v1",
       "original_checkpoint_sha256":CHECKPOINT_SHA,
       "source_trace_sha256":checksum(trace),
       "source_eight_projections_sha256":checksum(weights),
       "fixture_sha256":checksum(out),
       "trainable_lora_layers":[18,19,20,21],
       "trainable_target_modules":["Wqkv","Wo"],
       "trainable_lora_parameter_count":73728,
       "oracle_source":"Frozen PyTorch original Q15 outputs, no training",
       "synthetic_numeric_logit_target":True,
       "q15_train_dev_test_records":0,
       "production_approved":False,
       "full_supervised_q15_training_complete":False,
    }
    with out.with_suffix(".manifest.local.json").open("x",encoding="utf-8") as f:
        json.dump(info,f,indent=2)
    print(json.dumps(info,indent=2))
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--trace",required=True)
    ap.add_argument("--weights",required=True)
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    freeze(a.trace,a.weights,a.out)
