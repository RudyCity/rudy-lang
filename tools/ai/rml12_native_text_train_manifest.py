"""Produce sealed native Rudy TRAIN-only TEXT corpus from provenance-locked Q15.

Python here is an OFFLINE DATASET EXPORTER, never tokenizer/model/training runtime.
Reads 240 preregistered Q15-X TRAIN and 192 AI Silver Q15-AA TRAIN.
No DEV/TEST, no independent human gold and no model change.
Output is local ignored build/; fail closed on existing output.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CIKA=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd")
TOKEN=CIKA/"build/q15a-mmbert-headonly-reflex-guardian-v5/tokenizer/tokenizer.json"
MODEL=CIKA/"build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors"
SHA_TOKEN="1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a"
SHA_MODEL="cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6"

def sha(path):
    d=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""):d.update(chunk)
    return d.hexdigest()

def run(out,receipt):
    sys.path.insert(0,str(CIKA))
    from q15aa_train_silver import read as read_aa
    from q15x_preregistered_source import load_verified
    from model_runtime import label_spaces
    xx,_=load_verified()
    aa,_=read_aa()
    xx=[r for r in xx if r.get("split")=="train"]
    aa=[r for r in aa if r.get("split")=="train"]
    if len(xx)!=240 or len(aa)!=192:raise ValueError("TRAIN_COUNT_CHANGED")
    allrows=xx+aa
    ids={r["id"] for r in allrows}
    if len(ids)!=432 or len({r["family_id"] for r in allrows})!=36:
        raise ValueError("DUPLICATE_OR_FAMILY_DRIFT")
    label_types=label_spaces()
    vocab={x:label_types["sunguard."+x] for x in ("verdict","threat","severity")}
    sys.path.insert(0,str(ROOT/"tools/ai"))
    from rml05_q15_token_train_bridge import load_train
    original,_=load_train(CIKA)
    original_by_id={r["id"]:r for r in original}
    if set(original_by_id)!=ids:raise ValueError("PINNED_TRAIN_JOIN_CHANGED")
    if sha(TOKEN)!=SHA_TOKEN or sha(MODEL)!=SHA_MODEL:
        raise ValueError("FROZEN_ASSET_HASH_DRIFT")
    if out.exists() or receipt.exists():raise FileExistsError("OUTPUT_ALREADY_EXISTS")
    out.parent.mkdir(parents=True,exist_ok=True)
    lines=[]
    for r in allrows:
        if r.get("split")!="train" or r.get("human_gold") is not False or not r["text"]:
            raise ValueError("TRAIN_ONLY_AND_NO_HUMAN_GOLD")
        expected=original_by_id[r["id"]]["token_ids"]
        labels=r["labels"]["sunguard"]
        targets=[]
        for head in ("verdict","threat","severity"):
            if labels[head] not in vocab[head]:
                raise ValueError("INVALID_SUNGUARD_LABEL")
            targets.append(vocab[head].index(labels[head]))
        row={"id":r["id"],"family_id":r["family_id"],"split":"train",
          "human_gold":False,"label_source":"AI_SILVER","text":r["text"],
          "expected_token_ids":expected,"targets":targets}
        lines.append(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n")
    with out.open("x",encoding="utf-8",newline="\n") as f:f.writelines(lines)
    meta={"schema":"rudy.rml12.text-native-head-training-corpus.v1",
       "source_q15_x_train":240,"source_q15_aa_train":192,
       "count":len(lines),"family_count":36,
       "dev_test_consumed":False,"independent_human_gold":False,
       "ai_silver_training_only":True,"model_sha256":SHA_MODEL,
       "tokenizer_sha256":SHA_TOKEN,"dataset_sha256":sha(out)}
    with receipt.open("x",encoding="utf-8") as f:json.dump(meta,f,indent=2)
    print(json.dumps(meta,indent=2))
    return meta
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"build/rml12-mmbert/native-train-text-432.local.jsonl")
    p.add_argument("--receipt",type=Path,default=ROOT/"build/rml12-mmbert/native-train-text-432.receipt.json")
    a=p.parse_args();run(a.out,a.receipt)
