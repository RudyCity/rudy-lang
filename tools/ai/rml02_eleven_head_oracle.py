"""Offline 11-head reference logits from original frozen Q15 checkpoint.

Used to validate a native Rudy 1-token 22-layer encoder path. No model
training, no human-gold or DEV/TEST data. Head weights are frozen and read
directly from an original signed-off SafeTensors file.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from safetensors.torch import safe_open,load_file,save_file
from rudy_mmbert_checkpoint_contract import CHECKPOINT_SHA,checksum

def run(checkpoint,fixture,out):
    checkpoint=Path(checkpoint);fixture=Path(fixture);out=Path(out)
    if out.exists():raise FileExistsError("RML02_HEAD_ORACLE_ALREADY_EXISTS")
    if checksum(checkpoint)!=CHECKPOINT_SHA:
        raise ValueError("RML02_HEADS_PARENT_CHECKPOINT_DRIFT")
    trace=load_file(str(fixture))
    if len(trace["forward.final"].shape)!=2 or tuple(trace["forward.final"].shape)!=(1,384):
        raise ValueError("RML02_HEADS_TRACE_NOT_SINGLE_TOKEN")
    output={}
    with safe_open(str(checkpoint),framework="pt",device="cpu") as f:
        keys=[n for n in f.keys() if n.startswith("heads.") and n.endswith(".weight")]
        if len(keys)!=11:raise ValueError("RML02_EXPECTED_ELEVEN_Q15_HEADS")
        for key in keys:
            group=key.split(".")[1]
            w=f.get_tensor(key).float()
            b=f.get_tensor(f"heads.{group}.bias").float()
            if tuple(w.shape)!=(len(b),384):
                raise ValueError("RML02_HEAD_ORACLE_WEIGHT_SHAPE")
            output[f"head.{group}.weight"]=w.T.contiguous()
            output[f"head.{group}.bias"]=b.unsqueeze(0).contiguous()
            output[f"head.{group}.oracle"]=(trace["forward.final"] @ w.T+b).contiguous()
    out.parent.mkdir(parents=True,exist_ok=True)
    save_file(output,str(out))
    meta={
       "schema":"rudy.rml02.single-token-11-real-q15-heads.v1",
       "source_sha256":CHECKPOINT_SHA,
       "one_token_fixture_sha256":checksum(fixture),
       "head_count":11,"weight_count":11,"bias_count":11,
       "head_names":sorted({x.split(".")[1] for x in output}),
       "file_sha256":checksum(out),
       "no_human_gold":True,"no_training":True,
       "production_approved":False,
    }
    with out.with_suffix(".manifest.local.json").open("x",encoding="utf-8") as f:json.dump(meta,f,indent=2)
    print(json.dumps(meta,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    p.add_argument("--fixture",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    run(a.model,a.fixture,a.out)
