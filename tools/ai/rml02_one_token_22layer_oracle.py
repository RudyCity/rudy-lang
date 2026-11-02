"""Offline 1-token 22-layer forward oracle from frozen Q15 mmBERT.

Why 1 token: exact attention context is trivial (softmax length1 = 1),
so this isolates real pretrained LayerNorm + residual + gated GELU MLP.
This is a FIRST native encoder forward milestone, not attention/sequence
parity nor a real model training/evaluation benchmark.

This script does NOT perform training, nor alter the Q15 model.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
from safetensors.torch import save_file
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA

def produce(cika,out):
    cika=Path(cika);out=Path(out)
    if out.exists():raise FileExistsError("RML02_SINGLE_TOKEN_ORACLE_ALREADY_FROZEN")
    model_file=cika/"build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors"
    if checksum(model_file)!=CHECKPOINT_SHA:
        raise RuntimeError("RML02_FROZEN_SOURCE_CHECKPOINT_CHANGED")
    sys.path.insert(0,str(cika))
    from q15m_export_and_validate import load_candidate
    torch.set_num_threads(4)
    model,_,_=load_candidate()
    enc=model.base.encoder.eval()
    if len(enc.layers)!=22:
        raise RuntimeError("RML02_EXPECTED_22_LAYERS")
    packet={}
    def take(name):
        def callback(_m,_input,output):
            x=output[0] if isinstance(output,tuple) else output
            if x.shape!=(1,1,384):raise RuntimeError("RML02_TRACE_SHAPE_UNEXPECTED")
            packet[name]=x.detach().cpu().float().squeeze(1).contiguous()
        return callback
    hooks=[enc.embeddings.register_forward_hook(take("forward.embeddings"))]
    hooks.extend(enc.layers[i].register_forward_hook(take(f"forward.layer{i}"))
                 for i in range(22))
    tid=64573  # fixed synthetic 1-token fixture, not any Q15 TEST utterance
    try:
        with torch.inference_mode():
            output=enc(input_ids=torch.tensor([[tid]]),
                       attention_mask=torch.tensor([[1]])).last_hidden_state
    finally:
        for hook in hooks:hook.remove()
    packet["forward.final"]=output.detach().cpu().float().squeeze(1).contiguous()
    data=dict(packet)
    with torch.inference_mode():
        for i,l in enumerate(enc.layers):
            pre=f"layer{i}."
            if i:
                data[pre+"attnorm"]=l.attn_norm.weight.detach().float().cpu().contiguous()
            data[pre+"mlpnorm"]=l.mlp_norm.weight.detach().float().cpu().contiguous()
            # 1-token softmax attention is exactly v, Q and K irrelevant.
            data[pre+"Wv"]=l.attn.Wqkv.weight.detach().float().cpu()[768:1152].T.contiguous()
            data[pre+"Wattout"]=l.attn.Wo.weight.detach().float().cpu().T.contiguous()
            wi=l.mlp.Wi.weight.detach().float().cpu()
            data[pre+"Win"]=wi[:1152].T.contiguous()
            data[pre+"Wgate"]=wi[1152:].T.contiguous()
            data[pre+"Wmlpout"]=l.mlp.Wo.weight.detach().float().cpu().T.contiguous()
        data["forward.final_norm_weight"]=enc.final_norm.weight.detach().float().cpu().contiguous()
    out.parent.mkdir(parents=True,exist_ok=True)
    save_file(data,str(out))
    report={
        "schema":"rudy.rml02.original-mmbert-22layer-one-token-oracle.v1",
        "original_checkpoint_sha256":CHECKPOINT_SHA,
        "source":"Original frozen Q15 pretrained model; no training",
        "fixture_sha256":checksum(out),
        "token_id":tid,"attention_mask":[1],
        "layers":22,"token_count":1,"batch_size":1,
        "reference_layer_hidden_count":22,
        "tensor_count":len(data),
        "attention_case":"single token only: softmax(V)=V regardless Q/K",
        "global_local_attention_multitoken_verified":False,
        "rudy_full_encoder_forward_verified":False,
        "human_gold":False,"production_approved":False,
    }
    with out.with_suffix(".manifest.local.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cika",required=True)
    p.add_argument("--out",required=True)
    args=p.parse_args()
    produce(args.cika,args.out)
