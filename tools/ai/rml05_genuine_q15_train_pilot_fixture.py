"""Prepare four genuine labeled Q15 TRAIN cases for native Rudy pilot.

Offline PyTorch only computes frozen layer17 hidden states + original
11-head oracle outputs. Optimizer updates and supervised CE must be
executed by Rudy.exe, not by Python.

Selected frozen TRAIN row indices: ID information, EN unauthorized direct,
ID/EN educational quote and ID/EN untrusted forward. Heterogeneous token
lengths demonstrate per-step dynamic sequence handling in Rudy.

All 432 rows are tokenized elsewhere and available through sealed manifest.
This selected four-case pilot is not a generalization benchmark.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file,save_file

from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA
from rml02_two_token_attention_oracle import rope_matrix

SAMPLES=(0,5,10,11)
SOURCE=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd")

def build(records,weights,out):
    records=Path(records);weights=Path(weights);out=Path(out)
    if out.exists():raise FileExistsError("RML05_NATIVE_TRAIN_FIXTURE_ALREADY_FROZEN")
    sealed=json.loads(records.read_text(encoding="utf-8"))
    if (sealed["schema"]!="rudy.rml05.frozen-real-q15-train-tokens.v1"
        or sealed["rows"]!=432 or sealed["dev_rows"] or sealed["test_rows"] or
        sealed["model_parent_sha256"]!=CHECKPOINT_SHA):
        raise ValueError("RML05_UNTRUSTED_TRAIN_MANIFEST")
    parent=SOURCE/"build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors"
    if checksum(parent)!=CHECKPOINT_SHA:raise ValueError("RML05_MODEL_HASH_CHANGED")
    from transformers import AutoTokenizer
    tokenizer=SOURCE/"build/q15a-mmbert-headonly-reflex-guardian-v5/tokenizer"
    if checksum(tokenizer/"tokenizer.json")!=sealed["tokenizer_json_sha256"]:
        raise ValueError("RML05_TOKENIZER_ASSET_DRIFT")
    torch.set_num_threads(4)
    sys.path.insert(0,str(SOURCE))
    from q15m_export_and_validate import load_candidate
    model,tok,_=load_candidate()
    model=model.cpu().eval()
    original=load_file(str(weights))
    data={
        "head.verdict.weight":model.base.heads["sunguard__verdict"].weight.detach().float().cpu().T.contiguous(),
        "head.verdict.bias":model.base.heads["sunguard__verdict"].bias.detach().float().cpu().unsqueeze(0).contiguous(),
        "head.threat.weight":model.base.heads["sunguard__threat"].weight.detach().float().cpu().T.contiguous(),
        "head.threat.bias":model.base.heads["sunguard__threat"].bias.detach().float().cpu().unsqueeze(0).contiguous(),
        "head.severity.weight":model.base.heads["sunguard__severity"].weight.detach().float().cpu().T.contiguous(),
        "head.severity.bias":model.base.heads["sunguard__severity"].bias.detach().float().cpu().unsqueeze(0).contiguous(),
        "original.finalnorm.weight":original["original.finalnorm.weight"].contiguous(),
    }
    for key,tensor in original.items():
        if (key.startswith("layer") or key.startswith("scatter.") or
            key.startswith("select.")):
            data[key]=tensor.contiguous()
    runner=model.base.encoder.layers[17]
    received={}
    def hook(_mod,_input,out):
        received["hidden"]=out[0].detach().cpu().float().squeeze(0).contiguous()
    handle=runner.register_forward_hook(hook)
    selected=[]
    try:
        for n,index in enumerate(SAMPLES):
            row=sealed["data"][index]
            if row["index"]!=index or row["split"]!="train" or row["human_gold"]:
                raise RuntimeError("RML05_PILOT_ROW_SCOPE_INVALID")
            ids=torch.tensor([row["input_ids"]],dtype=torch.long)
            mask=torch.ones_like(ids)
            if ids.shape[1]!=row["length"] or row["length"]>50:
                raise RuntimeError("RML05_PILOT_TOKEN_DIM_INVALID")
            with torch.inference_mode():
                logits=model.base(ids,mask)
            input_=received.pop("hidden")
            if input_.shape!=(row["length"],384):
                raise RuntimeError("RML05_FROZEN_INPUT_WRONG_SHAPE")
            p=f"case{n}."
            data[p+"input.layer17"]=input_
            data[p+"rope.matrix"]=rope_matrix(row["length"],160000)
            data[p+"pool"]=torch.full((1,row["length"]),1./row["length"],dtype=torch.float32)
            data[p+"token_ids"]=ids.squeeze(0).contiguous()
            for head in ("verdict","threat","severity"):
                k="sunguard__"+head
                data[p+"reference."+head]=logits[k].detach().cpu().float().contiguous()
                data[p+"label."+head]=torch.tensor(
                    [row["sunguard_indices"][head]],dtype=torch.float32)
            selected.append({
                "index":index,"id":row["row_id"],"family":row["family_id"],
                "language":row["language"],"kind":row["kind"],
                "length":row["length"],"labels":row["sunguard_indices"],
            })
    finally:
        handle.remove()
    out.parent.mkdir(parents=True,exist_ok=True)
    save_file(data,str(out))
    report={
        "schema":"rudy.rml05.native-four-pretrained-lora-real-train-pilot.v1",
        "checkpoint_sha256":CHECKPOINT_SHA,
        "frozen_train_tokens_sha256":checksum(records),
        "tokenizer_sha256":sealed["tokenizer_json_sha256"],
        "fixture_sha256":checksum(out),
        "all_available_train_rows":432,
        "pilot_train_rows":len(selected),
        "pilot":selected,
        "dev_rows_used":0,"test_rows_used":0,
        "trainable_lora_parameters":73728,
        "encoder_first_18_layers":"precomputed offline immutable real checkpoint inference",
        "encoder_last_four_layers":"must be executed and trained in native Rudy",
        "actual_labels":True,"human_gold":False,
        "pytorch_training":False,"production_approved":False,
    }
    with out.with_suffix(".manifest.local.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tokens",required=True)
    p.add_argument("--weights",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    build(a.tokens,a.weights,a.out)
