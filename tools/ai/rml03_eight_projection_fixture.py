"""Extract all eight target REAL Q15 mmBERT weight tensors for native Rudy.

Offline PyTorch is used solely to build independent linear-output oracles.
Native Rudy executable must load the weight matrices, train LoRA and export.
No Q15 TEST/DEV, customers, labels or neural quality evaluation included.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from safetensors.torch import safe_open,save_file
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA,LORA_LAYERS

def run(model,out):
    model=Path(model);out=Path(out)
    if out.exists():raise FileExistsError("RML03_EIGHT_LAYER_FIXTURE_ALREADY_EXISTS")
    if checksum(model)!=CHECKPOINT_SHA:raise ValueError("RML03_BASE_HASH_DRIFT")
    torch.manual_seed(2011)
    samples=torch.randn((2,384))*0.09
    tensors={"probe.x":samples.contiguous()}
    targets=[]
    with safe_open(str(model),framework="pt",device="cpu") as f:
        for i in LORA_LAYERS:
            for module in ("Wqkv","Wo"):
                fullname=f"encoder.layers.{i}.attn.{module}.weight"
                actual=f.get_tensor(fullname)
                shape=(1152,384) if module=="Wqkv" else (384,384)
                if tuple(actual.shape)!=shape or actual.dtype!=torch.float32:
                    raise ValueError("RML03_WEIGHT_SHAPE_DTYPE_MISMATCH:"+fullname)
                label=f"layer{i}.{module}"
                transposed=actual.T.contiguous()
                prediction=samples@transposed
                target=prediction+0.05*torch.sin(torch.arange(prediction.shape[-1])*0.017+0.1*i)
                tensors[label+".weight"]=transposed
                tensors[label+".oracle"]=prediction.contiguous()
                tensors[label+".target"]=target.contiguous()
                targets.append({"label":label,"source":fullname,
                                "shape":list(transposed.shape)})
    out.parent.mkdir(parents=True,exist_ok=True)
    save_file(tensors,str(out))
    result={
        "schema":"rudy.rml03.eight-real-mmbert-lora-projections.v1",
        "research_only":True,"source_checkpoint_sha256":CHECKPOINT_SHA,
        "fixture_sha256":checksum(out),"target_count":len(targets),
        "lora_rank":8,"lora_alpha":16,"trainable_lora_parameter_count":73728,
        "targets":targets,"data":"synthetic fixed math oracle only",
        "parent_read_only":True,"no_q15_dev_test_used":True,
        "production_approved":False,
    }
    with out.with_suffix(".manifest.local.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
    print(json.dumps({"targets":len(targets),"fixture_sha256":checksum(out),
                      "lora_trainable":73728},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args();run(a.model,a.out)
