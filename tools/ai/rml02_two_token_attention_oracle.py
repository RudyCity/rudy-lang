"""Frozen two-token ModernBERT attention oracle for native Rudy.

Extracts REAL layer weights, split Q/K/V head matrices, position RoPE
rotation operator, layer outputs and original 11 classifier heads.
Python is only an OFFLINE oracle/fixture builder, not Rudy execution.

Two tokens exercise nontrivial attention softmax and RoPE. They do not
certify long-context local-vs-global masking or padding behavior.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from rudy_mmbert_checkpoint_contract import CHECKPOINT_SHA,checksum

TOKEN_IDS=(64573,9155)
NUM_LAYERS=22
HIDDEN=384
HEADS=6
HEAD_DIM=64

def rope_matrix(seq_len,theta):
    # row vectors are right-multiplied by R
    result=torch.zeros((seq_len*HEAD_DIM,seq_len*HEAD_DIM),dtype=torch.float32)
    for pos in range(seq_len):
        for j in range(HEAD_DIM//2):
            ang=pos/(float(theta)**(2*j/HEAD_DIM))
            c=torch.cos(torch.tensor(ang,dtype=torch.float32)).item()
            s=torch.sin(torch.tensor(ang,dtype=torch.float32)).item()
            k=pos*HEAD_DIM+j;other=k+HEAD_DIM//2
            result[k,k]=c;result[other,other]=c
            result[k,other]=s;result[other,k]=-s
    return result.contiguous()

def freeze(cika,out,*,token_ids=TOKEN_IDS,pad_last=False):
    cika=Path(cika);out=Path(out)
    if out.exists():raise FileExistsError("RML02_2TOKEN_ORACLE_ALREADY_FROZEN")
    checkpoint=cika/"build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors"
    if checksum(checkpoint)!=CHECKPOINT_SHA:
        raise ValueError("RML02_2TOKEN_FROZEN_CHECKPOINT_CHANGED")
    sys.path.insert(0,str(cika))
    from q15m_export_and_validate import load_candidate
    torch.set_num_threads(4)
    model,_,_=load_candidate()
    model=model.eval().cpu()
    encoder=model.base.encoder
    cfg=encoder.config
    if (len(encoder.layers)!=NUM_LAYERS or cfg.hidden_size!=HIDDEN
        or cfg.num_attention_heads!=HEADS or cfg.attention_dropout!=0):
        raise RuntimeError("RML02_2TOKEN_ARCH_CHANGED")
    data={}
    hooks=[]
    def save_hook(name):
        def hook(_module,_input,output):
            x=output[0] if isinstance(output,tuple) else output
            if tuple(x.shape)!=(1,len(token_ids),HIDDEN):
                raise RuntimeError("RML02_2TOKEN_TRACE_WRONG_DIMENSIONS")
            data[name]=x.detach().squeeze(0).cpu().float().contiguous()
        return hook
    hooks.append(encoder.embeddings.register_forward_hook(save_hook("trace.embeddings")))
    for layer_id,layer in enumerate(encoder.layers):
        hooks.append(layer.register_forward_hook(save_hook(f"trace.layer{layer_id}")))
    try:
        with torch.inference_mode():
            ids=torch.tensor([list(token_ids)],dtype=torch.long)
            mask=torch.ones_like(ids)
            if pad_last:mask[0,-1]=0
            hidden=encoder(input_ids=ids,attention_mask=mask).last_hidden_state
            data["trace.final"]=hidden.detach().squeeze(0).cpu().float().contiguous()
            data["trace.pooling_weights"]=mask.float()/mask.sum()
            additive=torch.zeros((len(token_ids),len(token_ids)),dtype=torch.float32)
            if pad_last:additive[:,-1]=-1e9
            data["trace.attention_mask"]=additive
    finally:
        for hook in hooks:hook.remove()
    with torch.inference_mode():
        data["final.weight"]=encoder.final_norm.weight.detach().cpu().float().contiguous()
        for i,layer in enumerate(encoder.layers):
            p=f"layer{i}."
            if i:
                data[p+"attnorm.weight"]=layer.attn_norm.weight.detach().float().cpu().contiguous()
            data[p+"mlpnorm.weight"]=layer.mlp_norm.weight.detach().float().cpu().contiguous()
            w=layer.attn.Wqkv.weight.detach().float().cpu()
            for h in range(HEADS):
                for kind,base in (("q",0),("k",384),("v",768)):
                    block=w[base+h*HEAD_DIM:base+(h+1)*HEAD_DIM,:]
                    data[p+f"{kind}.head{h}"]=block.T.contiguous()
            data[p+"attout.weight"]=layer.attn.Wo.weight.detach().float().cpu().T.contiguous()
            wi=layer.mlp.Wi.weight.detach().float().cpu()
            data[p+"mlpin.weight"]=wi[:1152].T.contiguous()
            data[p+"mlpgate.weight"]=wi[1152:].T.contiguous()
            data[p+"mlpout.weight"]=layer.mlp.Wo.weight.detach().float().cpu().T.contiguous()
            theta=cfg.global_rope_theta if i%cfg.global_attn_every_n_layers==0 else cfg.local_rope_theta
            data[p+"rope.matrix"]=rope_matrix(len(token_ids),theta)
        for name,head in model.base.heads.items():
            data[f"head.{name}.weight"]=head.weight.detach().float().cpu().T.contiguous()
            data[f"head.{name}.bias"]=head.bias.detach().float().cpu().unsqueeze(0).contiguous()
            data[f"head.{name}.oracle"]=head((hidden*mask.unsqueeze(-1)).sum(1)/mask.sum(1).unsqueeze(-1)).detach().float().cpu().contiguous()
    out.parent.mkdir(parents=True,exist_ok=True)
    save_file(data,str(out))
    report={
        "schema":"rudy.rml02.native-mmbert-two-token-attention-reference.v1",
        "frozen_model_sha256":CHECKPOINT_SHA,
        "source":"Original Q15 pretrained 22-layer model, offline PyTorch inference only",
        "fixture_sha256":checksum(out),
        "tokens":list(token_ids),"sequence_length":len(token_ids),"batch":1,
        "layers":NUM_LAYERS,"heads_per_layer":HEADS,
        "classifier_heads":11,"tensor_count":len(data),
        "attention_type":"six real Q/K/V heads per layer, RoPE position0+1, bidirectional softmax",
        "rotary_computed_in_rudy_with_frozen_rotation_matrix":True,
        "local_global_difference_tested":False,
        "padding_tested":pad_last,
        "training_completed":False,"production_approved":False,
    }
    with out.with_suffix(".manifest.local.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cika",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--masked-eight",action="store_true")
    args=p.parse_args()
    freeze(args.cika,args.out,token_ids=(64573,9155,1506,28447,823,15869,2201,1) if args.masked_eight else TOKEN_IDS,pad_last=args.masked_eight)
