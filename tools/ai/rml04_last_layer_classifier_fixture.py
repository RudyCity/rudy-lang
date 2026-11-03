"""Q15 real LAST ModernBERT layer + SunGuard classification gradient fixture.

Only ORIGINAL source weights: full layer21 attention six heads, LoRA
Wqkv and Wo, LayerNorm, gated MLP, final norm and frozen SunGuard verdict
head. Previous 21-layer frozen hidden traces from independent PyTorch
model; all layer21 forward/backward must run inside Rudy.

Synthetic numeric logit target, NOT Q15 real labels or human gold.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA

def build(trace,projections,out):
    trace=Path(trace);projections=Path(projections);out=Path(out)
    if out.exists():raise FileExistsError("RML04_LAST_LAYER_SOURCE_FROZEN")
    root=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")
    if checksum(root)!=CHECKPOINT_SHA:raise RuntimeError("RML04_PARENT_WEIGHTS_CHANGED")
    d=load_file(str(trace))
    w=load_file(str(projections))
    result={
        "input.layer20":d["trace.layer20"].contiguous(),
        "attnorm.weight":d["layer21.attnorm.weight"].contiguous(),
        "mlpnorm.weight":d["layer21.mlpnorm.weight"].contiguous(),
        "mlpin.weight":d["layer21.mlpin.weight"].contiguous(),
        "mlpgate.weight":d["layer21.mlpgate.weight"].contiguous(),
        "mlpout.weight":d["layer21.mlpout.weight"].contiguous(),
        "finalnorm.weight":d["final.weight"].contiguous(),
        "rope.matrix":d["layer21.rope.matrix"].contiguous(),
        "base.qkv":w["layer21.Wqkv.weight"].contiguous(),
        "base.wo":w["layer21.Wo.weight"].contiguous(),
        "pooling":torch.tensor([[0.5,0.5]],dtype=torch.float32),
        "classifier.weight":d["head.sunguard__verdict.weight"].contiguous(),
        "classifier.bias":d["head.sunguard__verdict.bias"].contiguous(),
        "oracle.logits":d["head.sunguard__verdict.oracle"].contiguous(),
        "oracle.last_hidden":d["trace.final"].contiguous(),
        "synthetic.logits_target":(d["head.sunguard__verdict.oracle"]+
             torch.tensor([[0.05,-0.03,0.04]],dtype=torch.float32)).contiguous(),
    }
    for head in range(6):
        scatter=torch.zeros((64,384),dtype=torch.float32)
        scatter[:,64*head:64*(head+1)]=torch.eye(64)
        result[f"scatter.head{head}"]=scatter
        for idx,name in enumerate(("q","k","v")):
            sel=torch.zeros((1152,64),dtype=torch.float32)
            sel[idx*384+head*64:idx*384+(head+1)*64,:]=torch.eye(64)
            result[f"select.{name}.head{head}"]=sel
    out.parent.mkdir(parents=True,exist_ok=True)
    save_file(result,str(out))
    report={
       "schema":"rudy.rml04.native-q15-lastlayer-classifier-training-fixture.v1",
       "original_v5_sha256":CHECKPOINT_SHA,
       "trace_sha256":checksum(trace),
       "eight_projection_source_sha256":checksum(projections),
       "fixture_sha256":checksum(out),
       "trainable_layers":[21],
       "frozen_layers":list(range(21)),
       "targets":["attn.Wqkv","attn.Wo"],
       "trainable_lora_parameters":18432,
       "classifier":"sunguard__verdict",
       "synthetic_target_only":True,
       "q15_train_or_dev_or_test_rows":0,
       "full_22layer_training_complete":False,
       "production_approved":False,
    }
    with out.with_suffix(".manifest.local.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--trace",required=True)
    a.add_argument("--projections",required=True)
    a.add_argument("--out",required=True)
    v=a.parse_args();build(v.trace,v.projections,v.out)
