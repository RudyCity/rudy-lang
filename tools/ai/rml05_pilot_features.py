"""Build real Q15 TRAIN-only, variable length native Rudy last-four layer pilot.

Frozen original Q15 encoder layers 0..17 and tokenizer run OFFLINE via
PyTorch to create immutable cache for four representative AI Silver TRAIN
examples: info, direct, quote, forwarded, across ID/EN/code-mixed.

Rudy alone must run layers18..21 and optimize true supervised verdict
labels. Feature extraction is NOT native; this is a hybrid boundary
experiment. No consumed DEV/TEST and no human gold.
"""
from __future__ import annotations
import argparse,json,sys,math
from pathlib import Path
import torch
from safetensors.torch import save_file

from rml05_q15_token_train_bridge import read
from rudy_mmbert_checkpoint_contract import CHECKPOINT_SHA,checksum

SELECT=(240,245,250,243)
MODEL_ROOT="build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors"
THETA=160000.

def generate(cika,corpus,out):
    cika=Path(cika);corpus=Path(corpus);out=Path(out)
    if out.exists():raise FileExistsError("RML05_REAL_TRAIN_PILOT_FROZEN")
    train,manifest=read(corpus)
    if manifest["records"]!=432 or manifest["test"]!=0 or manifest["dev"]!=0:
        raise ValueError("RML05_TRAIN_CORPUS_DRIFT")
    if checksum(cika/MODEL_ROOT)!=CHECKPOINT_SHA:
        raise ValueError("RML05_MODEL_HASH_CHANGED")
    pilot=[train[i] for i in SELECT]
    if {row["kind"] for row in pilot}!={"info","direct","quote","forward"}:
        raise ValueError("RML05_NOT_FOUR_CONTEXTS")
    sys.path.insert(0,str(cika))
    from q15m_export_and_validate import load_candidate
    torch.set_num_threads(4)
    model,tok,_=load_candidate()
    model=model.base.cpu().eval() # Use frozen original 11 heads, no adapter.
    rows={}
    last_hidden={}
    def input_hook(_module,input_):
        last_hidden["x"]=input_[0].detach().float().cpu().contiguous()
    h=model.encoder.layers[18].register_forward_pre_hook(input_hook)
    try:
        with torch.inference_mode():
            for index,entry in enumerate(pilot):
                tokens=torch.tensor([entry["token_ids"]],dtype=torch.long)
                mask=torch.ones_like(tokens)
                last_hidden.clear()
                output=model(tokens,mask)
                if "x" not in last_hidden:raise RuntimeError("RML05_FROZEN_L17_CAPTURE_MISSING")
                sequence=last_hidden["x"].squeeze(0)
                n=sequence.shape[0]
                if n!=entry["n_tokens"] or n>64:
                    raise RuntimeError("RML05_TOKEN_LENGTH_CAPTURE_MISMATCH")
                name=f"sample{index}."
                rows[name+"layer17"]=sequence
                # RoPE equivalent to ModernBertRotaryEmbedding with theta.
                freq=torch.arange(0,64,2,dtype=torch.float32)
                inv=1.0/(THETA**(freq/64.))
                angles=torch.arange(n,dtype=torch.float32).unsqueeze(1)*inv.unsqueeze(0)
                embed=torch.cat((angles,angles),dim=-1)
                rows[name+"cos"]=embed.cos().contiguous()
                rows[name+"sin"]=embed.sin().contiguous()
                rows[name+"attention_mask"]=torch.zeros((n,n),dtype=torch.float32)
                rows[name+"pool"]=torch.full((1,n),1.0/n,dtype=torch.float32)
                rows[name+"oracle"]=output["sunguard__verdict"].contiguous()
                target=torch.zeros((1,3),dtype=torch.float32)
                target[0,entry["verdict_index"]]=1.
                rows[name+"one_hot"]=target
    finally:
        h.remove()
    # Mathematical rotate_half for row vector x: [-x[32:],x[:32]]
    rotate=torch.zeros((64,64),dtype=torch.float32)
    for j in range(32):
        rotate[32+j,j]=-1
        rotate[j,32+j]=1
    rows["rotate_half"]=rotate.contiguous()
    out.parent.mkdir(parents=True,exist_ok=True)
    save_file(rows,str(out))
    info={
        "schema":"rudy.rml05.real-ai-silver-verdict-native-pilot.v1",
        "original_v5_sha256":CHECKPOINT_SHA,
        "source_corpus_sha256":manifest["corpus_sha256"],
        "fixture_sha256":checksum(out),
        "source_family_count":len({r["family_id"] for r in pilot}),
        "samples":len(pilot),
        "sample_ids":[r["id"] for r in pilot],
        "sample_lengths":[r["n_tokens"] for r in pilot],
        "verdicts":[r["verdict"] for r in pilot],
        "languages":[r["language"] for r in pilot],
        "train_only":True,
        "human_gold":False,
        "dev_or_test_consumed":False,
        "features_extracted_by_offline_pytorch":True,
        "native_tokenizer_implemented":False,
        "native_first_18_layers_implemented_for_this_pilot":False,
        "native_last_4_trainable_layers":True,
        "production_approved":False,
        "release_decision":"NO_GO",
    }
    with out.with_suffix(".manifest.local.json").open("x",encoding="utf-8") as f:
        json.dump(info,f,indent=2)
    print(json.dumps(info,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cika",required=True)
    p.add_argument("--corpus",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    generate(a.cika,a.corpus,a.out)
