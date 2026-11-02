"""Strict, read-only manifest oracle for Senopati Q15 mmBERT safetensors.

This is a MODEL CONTRACT tool, not the training implementation. It reads
safetensors HEADER metadata only (no model tensors), validates the official
Q15 v5 checkpoint structure, and pins the exact tensor names, shapes, dtypes
and SHA256. It fails closed on unknown/missing tensor names and incorrect
LoRA target placement. No model/adapter file is ever modified.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import struct
from pathlib import Path

CHECKPOINT_SHA="cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6"
Q15U_SHA="b3acc7921665b63cb3e2c1037c37ece4e5ebdbd81731bf16aebcd9b3e404588a"
LORA_LAYERS=(18,19,20,21)
LORA_RANK=8
LORA_ALPHA=16
HIDDEN=384
ATTN_QKV=1152
STAGES=22
ATTN_HEADS=6
VOCAB=256000

def checksum(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def read_header(path):
    size=path.stat().st_size
    if size<10:raise ValueError("RML01_INVALID_SAFETENSORS_TOO_SHORT")
    with path.open("rb") as f:
        n,=struct.unpack("<Q",f.read(8))
        if n>32*1024*1024 or n+8>size:
            raise ValueError("RML01_HEADER_OUT_OF_BOUNDS")
        raw=f.read(n)
    try:meta=json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError,json.JSONDecodeError) as exc:
        raise ValueError("RML01_HEADER_JSON_INVALID") from exc
    if not isinstance(meta,dict):raise ValueError("RML01_INVALID_ROOT")
    records={}
    windows=[]
    itemsize={"F32":4,"BF16":2,"F16":2,"F64":8,
              "I64":8,"I32":4,"I16":2,"I8":1,"U8":1,"BOOL":1}
    for name,info in meta.items():
        if name=="__metadata__":continue
        if (not isinstance(name,str) or not name
            or not isinstance(info,dict) or set(info)!={"dtype","shape","data_offsets"}):
            raise ValueError("RML01_UNRECOGNIZED_TENSOR_HEADER")
        shape=info["shape"];off=info["data_offsets"];dtype=info["dtype"]
        if (not isinstance(shape,list) or not shape
            or any(type(d) is not int or d<=0 for d in shape)
            or not isinstance(off,list) or len(off)!=2
            or any(type(v) is not int for v in off)
            or not 0<=off[0]<off[1]<=size-(n+8)
            or dtype not in itemsize):
            raise ValueError("RML01_BAD_SHAPE_DTYPE_OR_OFFSET:"+name)
        elements=1
        for dim in shape:elements*=dim
        if (off[1]-off[0])!=elements*itemsize[dtype]:
            raise ValueError("RML01_TENSOR_LENGTH_MISMATCH:"+name)
        windows.append((off[0],off[1],name))
        records[name]={"dtype":dtype,"shape":shape,"data_offsets":off}
    windows.sort()
    for previous,current in zip(windows,windows[1:]):
        if previous[1]>current[0]:
            raise ValueError("RML01_TENSOR_OFFSETS_OVERLAP")
    return records

def expected_encoder():
    expected={
        "encoder.embeddings.tok_embeddings.weight":[VOCAB,HIDDEN],
        "encoder.embeddings.norm.weight":[HIDDEN],
        "encoder.final_norm.weight":[HIDDEN],
    }
    for i in range(STAGES):
        pre=f"encoder.layers.{i}."
        expected[pre+"attn.Wqkv.weight"]=[ATTN_QKV,HIDDEN]
        expected[pre+"attn.Wo.weight"]=[HIDDEN,HIDDEN]
        expected[pre+"mlp.Wi.weight"]=[HIDDEN*6,HIDDEN]
        expected[pre+"mlp.Wo.weight"]=[HIDDEN,HIDDEN*3]
        expected[pre+"mlp_norm.weight"]=[HIDDEN]
        if i>0:expected[pre+"attn_norm.weight"]=[HIDDEN]
    return expected

def inspect(model,adapter=None):
    model=Path(model)
    sha=checksum(model)
    if sha!=CHECKPOINT_SHA:
        raise ValueError("RML01_Q15_FROZEN_CHECKPOINT_HASH_MISMATCH")
    tensor=read_header(model)
    encoder=expected_encoder()
    for name,shape in encoder.items():
        if name not in tensor or tensor[name]["shape"]!=shape:
            raise ValueError("RML01_ENCODER_TENSOR_MISSING_OR_WRONG_SHAPE:"+name)
    encoder_names={name for name in tensor if name.startswith("encoder.")}
    if encoder_names!=set(encoder):
        raise ValueError("RML01_ENCODER_UNEXPECTED_NAMES:"+repr(sorted(encoder_names-set(encoder))[:6]))
    heads=[name for name in tensor if name.startswith("heads.")]
    base_names={n.rsplit(".",1)[0] for n in heads}
    if len(base_names)!=11 or len(heads)!=22:
        raise ValueError("RML01_Q15_MUST_HAVE_11_HEADS")
    for base in base_names:
        weight=tensor.get(base+".weight");bias=tensor.get(base+".bias")
        if (not weight or not bias or len(weight["shape"])!=2
            or weight["shape"][1]!=HIDDEN
            or bias["shape"]!=[weight["shape"][0]]):
            raise ValueError("RML01_BAD_HEAD_SHAPE:"+base)
    if len(tensor)!=len(encoder)+22:
        raise ValueError("RML01_CHECKPOINT_UNKNOWN_TENSORS")
    dtype_counts={}
    for record in tensor.values():
        dtype_counts[record["dtype"]]=dtype_counts.get(record["dtype"],0)+1
    if any(x not in {"F32","BF16","F16"} for x in dtype_counts):
        raise ValueError("RML01_UNSUPPORTED_MODEL_TENSOR_DTYPE")
    targets=[]
    for i in LORA_LAYERS:
        for projection in ("Wqkv","Wo"):
            name=f"encoder.layers.{i}.attn.{projection}.weight"
            out_dim,in_dim=tensor[name]["shape"]
            targets.append({"weight":name,"in_dim":in_dim,"out_dim":out_dim,
                            "r":LORA_RANK,"alpha":LORA_ALPHA,
                            "A":[LORA_RANK,in_dim],
                            "B":[out_dim,LORA_RANK]})
    param_count=sum(t["r"]*(t["in_dim"]+t["out_dim"]) for t in targets)
    if param_count!=73728:
        raise ValueError("RML01_LORA_PARAMETER_COUNT_MISMATCH")
    adapter_result=None
    if adapter is not None:
        adapter=Path(adapter);hash_=checksum(adapter)
        if hash_!=Q15U_SHA:
            raise ValueError("RML01_Q15U_PARENT_ADAPTER_HASH_CHANGED")
        names=read_header(adapter)
        adapter_result={"sha256":hash_,"tensor_count":len(names),"tensor_names":sorted(names)}
    return {
        "schema":"rudy.rml01.mmbert-small-q15-model-contract.v1",
        "research_only":True,"training_implemented":False,
        "model_sha256":sha,"model_bytes":model.stat().st_size,
        "encoder_layers":STAGES,"hidden_size":HIDDEN,"attention_heads":ATTN_HEADS,
        "vocab_size":VOCAB,"tensor_count":len(tensor),
        "head_count":len(base_names),"dtype_counts":dtype_counts,
        "tensors":tensor,"lora_targets":targets,"lora_parameter_count":param_count,
        "parent_q15u_adapter":adapter_result,
        "checks":{"shape_complete":True,"offsets_valid":True,
                  "source_sha_pinned":True,"frozen_8_heads_included":True},
        "production_approved":False,
    }

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    output=Path(args.out)
    if output.exists():raise FileExistsError("RML01_CONTRACT_IMMUTABLE")
    report=inspect(args.model,args.adapter)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)
    print(json.dumps({"model_sha256":report["model_sha256"],
      "tensor_count":report["tensor_count"],"head_count":report["head_count"],
      "lora_trainable_parameters":report["lora_parameter_count"],
      "target_count":len(report["lora_targets"]),"output":str(output)},indent=2))

if __name__=="__main__":
    main()
