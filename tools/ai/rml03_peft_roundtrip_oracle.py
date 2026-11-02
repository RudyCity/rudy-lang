"""Verify that REAL Rudy-generated LoRA safetensors load into PEFT.

Python here is an INDEPENDENT INTEROPERABILITY ORACLE ONLY. It never
trains, saves or modifies the adapter tensors produced by Rudy. Packaging
writes adapter_config.json metadata and copies native adapter bytes. The
actual weights/optimizer steps were exclusively produced by Rudy.exe.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from peft import LoraConfig,PeftModel,get_peft_model_state_dict
from safetensors.torch import load_file
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA,LORA_LAYERS

def verify(root,source,out):
    root=Path(root);source=Path(source);out=Path(out)
    proof=out/"rml03_peft_oracle.local.json"
    if out.exists():
        raise FileExistsError("RML03_PACKAGING_MUST_BE_NEW")
    if not (root/"q15m_export_and_validate.py").is_file():
        raise RuntimeError("RML03_REFERENCE_MODEL_MISSING")
    tensor=load_file(str(source))
    targets=[f"layers.{i}.attn.{mod}"
             for i in LORA_LAYERS for mod in ("Wqkv","Wo")]
    names={f"base_model.model.{p}.lora_{ab}.weight"
           for p in targets for ab in ("A","B")}
    if set(tensor)!=names:
        raise ValueError("RML03_NATIVE_ADAPTER_KEYS_NOT_EXACT_PEPT")
    total=0
    for p in targets:
        targetout=1152 if p.endswith("Wqkv") else 384
        shapeA=(8,384);shapeB=(targetout,8)
        A=tensor[f"base_model.model.{p}.lora_A.weight"]
        B=tensor[f"base_model.model.{p}.lora_B.weight"]
        if (tuple(A.shape)!=shapeA or tuple(B.shape)!=shapeB
            or A.dtype!=torch.float64 and A.dtype!=torch.float32
            or B.dtype!=torch.float64 and B.dtype!=torch.float32
            or not A.isfinite().all() or not B.isfinite().all()
            or not bool(torch.count_nonzero(B))):
            raise ValueError("RML03_INVALID_ADAPTER_TENSORS:"+p)
        total+=A.numel()+B.numel()
    if total!=73728:
        raise ValueError("RML03_NATIVE_TRAINABLE_PARAMETER_MISMATCH")
    cfg=LoraConfig(
        r=8,lora_alpha=16,lora_dropout=0.,bias="none",
        target_modules=targets,
        base_model_name_or_path="jhu-clsp/mmBERT-small",
        inference_mode=True)
    out.mkdir(parents=True,exist_ok=False)
    cfg.save_pretrained(str(out))
    shutil.copyfile(source,out/"adapter_model.safetensors")
    # Load the actual frozen Q15 encoder, NOT a random imitation.
    sys.path.insert(0,str(root))
    from q15m_export_and_validate import load_candidate
    torch.set_num_threads(4)
    model,tokenizer,_=load_candidate()
    parent=root/"build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors"
    if checksum(parent)!=CHECKPOINT_SHA:
        raise ValueError("RML03_PARENT_CHECKPOINT_DRIFT")
    encoder=model.base.encoder
    wrapped=PeftModel.from_pretrained(encoder,str(out),is_trainable=False)
    readback=get_peft_model_state_dict(wrapped)
    if set(readback)!=names:
        raise ValueError("RML03_PEPT_ROUNDTRIP_MISSING_KEYS")
    for k in names:
        if not torch.equal(readback[k].cpu(),tensor[k].cpu()):
            raise ValueError("RML03_PEPT_ROUNDTRIP_NUMERICAL_DRIFT:"+k)
    x=torch.linspace(-.13,.14,768,dtype=torch.float32).reshape(2,384)
    max_abs_delta=0.
    max_manual_diff=0.
    changed=0
    with torch.inference_mode():
        for p in targets:
            layer=wrapped.base_model.model
            for piece in p.split("."):
                if piece.isdecimal():layer=layer[int(piece)]
                else:layer=getattr(layer,piece)
            if not hasattr(layer,"base_layer"):
                raise RuntimeError("RML03_PEPT_WRAPPED_LINEAR_NOT_INSTALLED:"+p)
            original=layer.base_layer(x)
            actual=layer(x)
            A=tensor[f"base_model.model.{p}.lora_A.weight"].to(x.dtype)
            B=tensor[f"base_model.model.{p}.lora_B.weight"].to(x.dtype)
            formula=original+2.0*((x@A.T)@B.T)
            max_manual_diff=max(max_manual_diff,float((actual-formula).abs().max()))
            effect=float((actual-original).abs().max())
            max_abs_delta=max(max_abs_delta,effect)
            changed+=int(effect>0)
    if max_manual_diff>2e-4 or changed!=8:
        raise RuntimeError("RML03_PEPT_FULL_ORACLE_FORWARD_MISMATCH")
    report={
        "schema":"rudy.rml03.native-trained-lora-peft-roundtrip.v1",
        "source":"native Rudy C11 autograd/AdamW",
        "native_adapter_sha256":checksum(source),
        "peft_adapter_sha256":checksum(out/"adapter_model.safetensors"),
        "source_weights_unchanged":True,
        "parent_checkpoint_sha256":CHECKPOINT_SHA,
        "real_pretrained_q15_encoder":True,
        "lora_target_count":len(targets),
        "lora_tensor_count":len(tensor),
        "trainable_encoder_lora_parameters":total,
        "peft_loaded_all_tensors_exactly":True,
        "peft_forward_max_delta_vs_manual":max_manual_diff,
        "peft_forward_all_8_target_modules_effective":changed==8,
        "max_abs_lora_effect":max_abs_delta,
        "no_python_training":True,
        "neural_full_22_layer_rudy_train_complete":False,
        "production_approved":False,
        "release_decision":"NO_GO",
    }
    with proof.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--cika",required=True)
    a.add_argument("--native",required=True)
    a.add_argument("--out",required=True)
    args=a.parse_args()
    verify(args.cika,args.native,args.out)
