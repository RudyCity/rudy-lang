"""Offline oracle-only fixture builder for RML-02 pretrained Rudy LoRA.

Extracts ONE genuine frozen Q15 mmBERT Wqkv tensor and transposes from HF
[out,in] to Rudy nn.LoRALinear [in,out]. Includes a fixed synthetic input
and task target. Writes a small F32 fixture; the actual LoRA update MUST be
computed by Rudy native executable, not PyTorch subprocess.

No customer data, no Q15 test/DEV, no model or parent checkpoint mutation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import safe_open,save_file

from rudy_mmbert_checkpoint_contract import CHECKPOINT_SHA,checksum

SOURCE_KEY="encoder.layers.21.attn.Wqkv.weight"
NATIVE_KEY="rml02.pretrained.Wqkv_transposed"
INPUT_KEY="rml02.synthetic.x"
TARGET_KEY="rml02.synthetic.target"
OUTPUT_KEY="rml02.synthetic.pytorch_forward"

def produce(model,out):
    model=Path(model);out=Path(out)
    if out.exists():raise FileExistsError("RML02_PRETRAINED_FIXTURE_ALREADY_EXISTS")
    if checksum(model)!=CHECKPOINT_SHA:
        raise ValueError("RML02_PARENT_CHECKPOINT_DRIFT")
    with safe_open(str(model),framework="pt",device="cpu") as f:
        weight=f.get_tensor(SOURCE_KEY)
    if tuple(weight.shape)!=(1152,384) or weight.dtype!=torch.float32:
        raise ValueError("RML02_PRETRAINED_QKV_UNEXPECTED")
    torch.manual_seed(1221)
    x=torch.randn((2,384),dtype=torch.float32)*.1
    transposed=weight.T.contiguous()
    baseline=x@transposed
    target=baseline+0.05*torch.sin(torch.arange(1152,dtype=torch.float32)).unsqueeze(0)
    result={NATIVE_KEY:transposed,INPUT_KEY:x,
            TARGET_KEY:target,OUTPUT_KEY:baseline}
    out.parent.mkdir(parents=True,exist_ok=True)
    save_file(result,str(out))
    report={
       "schema":"rudy.rml02.true-pretrained-qkv-shape-oracle.v1",
       "model_sha256":CHECKPOINT_SHA,"source_tensor":SOURCE_KEY,
       "native_tensor":NATIVE_KEY,
       "source_shape":[1152,384],"native_shape":[384,1152],
       "synthetic_x_shape":[2,384],
       "origin":"SYNTHETIC_MATH_NOT_HUMAN_GOLD",
       "pretrained_weights_from_real_q15_checkpoint":True,
       "pytorch_is_oracle_only":True,
       "rudy_training_not_yet_verified":True,
       "file_sha256":checksum(out),
       "baseline_mean":float(baseline.mean()),
       "baseline_first":float(baseline[0,0]),
       "initial_mse_target":float(((target-baseline)**2).mean()),
       "data_used":"NO_TEST_NO_DEV_NO_GOLD",
    }
    with out.with_suffix(".manifest.local.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k in (
        "file_sha256","source_shape","native_shape","baseline_first",
        "initial_mse_target")},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    produce(a.model,a.out)
