"""One REAL local (layer1) and global (layer0) ModernBERT attention oracle.

129 synthetic token IDs exceed local attention radius 64, so local-vs-
global outputs genuinely differ. Original Q15 pretrained weights used.
Python generates frozen Q/K *after* RoPE for this targeted native SDPA
operator test; native Rudy must compute masked attention and apply Wo.
It does NOT certify native RoPE at 129 tokens or full 129-token encoder.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
from safetensors.torch import save_file
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA

LENGTH=129

def make(cika,out):
    cika=Path(cika);out=Path(out)
    if out.exists():raise FileExistsError("RML02_LONG_LOCAL_MASK_ALREADY_FROZEN")
    source=cika/"build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors"
    if checksum(source)!=CHECKPOINT_SHA:raise RuntimeError("RML02_PARENT_CHECKPOINT_HASH_CHANGED")
    sys.path.insert(0,str(cika))
    from q15m_export_and_validate import load_candidate
    from transformers.models.modernbert.modeling_modernbert import apply_rotary_pos_emb
    torch.set_num_threads(4)
    model,_,_=load_candidate()
    encoder=model.base.encoder.cpu().eval()
    # Actual Q15 model configured eager attention and local radius=64.
    if (encoder.config.local_attention!=128 or
        encoder.config._attn_implementation!="eager" or
        encoder.config.global_attn_every_n_layers!=3):
        raise RuntimeError("RML02_LOCAL_ATTENTION_ARCH_EXPECTATION_CHANGED")
    ids=torch.tensor([[64573,9155,1506,28447,823,15869,2201,
                       *([1542,1942,300,745]*30),
                       2,3]],dtype=torch.long)
    if ids.shape!=(1,LENGTH):raise RuntimeError("RML02_TOKEN_GENERATION_WRONG_SIZE")
    mask=torch.ones_like(ids)
    saved={}
    layer=encoder.layers[1]
    def hook_in(_module,inputs):
        saved["attn_input"]=inputs[0].detach().clone()
    def hook_out(_module,_inputs,result):
        saved["actual"]=result[0].detach().clone()
    handles=[layer.attn.register_forward_pre_hook(hook_in),
             layer.attn.register_forward_hook(hook_out)]
    try:
        with torch.inference_mode():
            encoder(input_ids=ids,attention_mask=mask)
    finally:
        for h in handles:h.remove()
    hidden=saved["attn_input"]
    if hidden.shape!=(1,LENGTH,384):raise RuntimeError("RML02_LOCAL_CAPTURE_WRONG")
    data={}
    with torch.inference_mode():
        qkv=layer.attn.Wqkv(hidden).reshape(1,LENGTH,3,6,64)
        # Correct qkv ordering: [batch, head, 3, seq, dim].
        q,k,v=qkv.transpose(3,1).unbind(dim=2)
        pos=torch.arange(LENGTH,dtype=torch.long).unsqueeze(0)
        cos,sin=layer.attn.rotary_emb(qkv,position_ids=pos)
        q,k=apply_rotary_pos_emb(q,k,cos,sin)
        global_mask,local_mask=encoder._update_attention_mask(mask,False)
        gm=global_mask[0,0].float().contiguous()
        lm=local_mask[0,0].float().contiguous()
        data["mask.global"]=gm
        data["mask.local"]=lm
        local_heads=[]
        global_heads=[]
        for head in range(6):
            qq=q[0,head].float().contiguous()
            kk=k[0,head].float().contiguous()
            vv=v[0,head].float().contiguous()
            data[f"head{head}.q_rope"]=qq
            data[f"head{head}.k_rope"]=kk
            data[f"head{head}.v"]=vv
            local_heads.append(torch.nn.functional.scaled_dot_product_attention(
                qq,kk,vv,attn_mask=lm))
            global_heads.append(torch.nn.functional.scaled_dot_product_attention(
                qq,kk,vv,attn_mask=gm))
        local_flat=torch.cat(local_heads,dim=-1)
        global_flat=torch.cat(global_heads,dim=-1)
        wo=layer.attn.Wo.weight.detach().float().cpu()
        data["attout.weight"]=wo.T.contiguous()
        data["oracle.local"]=layer.attn.Wo(local_flat).contiguous()
        data["oracle.global"]=layer.attn.Wo(global_flat).contiguous()
        delta=float((data["oracle.local"]-data["oracle.global"]).abs().max())
        hf_diff=float((data["oracle.local"]-saved["actual"][0]).abs().max())
        if delta<=1e-5 or hf_diff>1e-4:
            raise RuntimeError("RML02_LOCAL_GLOBAL_ORACLE_INVALID")
        if not (bool((lm<0).any()) and bool((gm>=0).all())):
            raise RuntimeError("RML02_LOCAL_MASK_NOT_DISTINCT")
    out.parent.mkdir(parents=True,exist_ok=True)
    save_file(data,str(out))
    meta={
        "schema":"rudy.rml02.real-local-vs-global-window129.v1",
        "source_checkpoint_sha256":CHECKPOINT_SHA,
        "fixture_sha256":checksum(out),
        "seq_len":LENGTH,"layer":1,
        "window_radius":64,
        "attention_heads":6,
        "local_global_reference_max_abs_difference":delta,
        "hf_model_vs_composed_reference_max_abs_delta":hf_diff,
        "rotary_values_supplied_by_offline_reference":True,
        "native_rotary_129_tested":False,
        "native_sdpa_window_129_to_be_tested":True,
        "full_encoder_129_forward_tested":False,
        "training_completed":False,
        "production_approved":False,
    }
    with out.with_suffix(".manifest.local.json").open("x",encoding="utf-8") as f:
        json.dump(meta,f,indent=2)
    print(json.dumps(meta,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cika",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    make(a.cika,a.out)
