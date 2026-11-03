"""RML-05 Q15 STRICT read-only supervised TRAIN-only tokenizer bridge.

Imports only Q15-X train 240, Q15-AA train 192 via each project's
registered provenance/manifest guards. Creates an immutable, explicitly
AI-self-labeled local token corpus for native Rudy. No DEV/TEST or
independent human gold, and no training done in Python.

Rudy still needs complete native tokenizer and first 18-layer encoder:
this is a verified OFFLINE bridge to support meaningful native training
on the last four layers, NOT a claim of end-to-end tokenization in Rudy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import hashlib
import sys
from pathlib import Path

from rudy_mmbert_checkpoint_contract import CHECKPOINT_SHA,checksum

MAX_TOKENS=256
EXPECTED_COUNT=432
def _canonical(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,
                      separators=(",",":"))

def load_train(cika):
    cika=Path(cika)
    sys.path.insert(0,str(cika))
    from q15aa_train_silver import read as aa_read
    from q15x_preregistered_source import load_verified
    from q15aa_train_silver import norm
    from model_runtime import label_spaces
    from q15m_export_and_validate import load_candidate

    aa,lock_a=aa_read()
    xx,lock_x=load_verified()
    xx=[row for row in xx if row.get("split")=="train"]
    if len(aa)!=192 or len(xx)!=240:
        raise ValueError("RML05_Q15_SILVER_TRAIN_COUNT_CHANGED")
    allrows=xx+aa
    if len(allrows)!=EXPECTED_COUNT or len({r["id"] for r in allrows})!=EXPECTED_COUNT:
        raise ValueError("RML05_DUPLICATE_IDS_OR_WRONG_SIZE")
    if len({norm(r["text"]) for r in allrows})!=EXPECTED_COUNT:
        raise ValueError("RML05_TRAIN_EXACT_TEXT_DUPLICATION")
    if len({r["family_id"] for r in allrows})!=36:
        raise ValueError("RML05_FAMILY_COUNT_NOT_36")
    verdicts=label_spaces()["sunguard.verdict"]
    if set(verdicts)!={"ALLOW","REVIEW","BLOCK"}:
        raise ValueError("RML05_UNEXPECTED_VERDICT_ONTOLOGY")
    if any(r.get("split")!="train" or r.get("human_gold") is not False
           or r["labels"]["sunguard"]["verdict"] not in verdicts
           for r in allrows):
        raise ValueError("RML05_NONTRAIN_GOLD_OR_BAD_LABEL")
    frozen=cika/"build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors"
    if checksum(frozen)!=CHECKPOINT_SHA:
        raise ValueError("RML05_FROZEN_Q15_ORIGINAL_HASH_CHANGED")
    model,tok,_=load_candidate()
    del model
    corpus=[]
    for row in allrows:
        ids=tok.encode(row["text"],add_special_tokens=True,
                       truncation=False)
        if not (3<=len(ids)<=MAX_TOKENS):
            raise ValueError("RML05_UNSUPPORTED_REAL_TOKEN_LENGTH:"+row["id"])
        corpus.append({
          "id":row["id"],"family_id":row["family_id"],
          "language":row["language"],"kind":row["kind"],
          "split":"train","token_ids":ids,
          "attention_mask":[1]*len(ids),"n_tokens":len(ids),
          "verdict":row["labels"]["sunguard"]["verdict"],
          "verdict_index":verdicts.index(row["labels"]["sunguard"]["verdict"]),
          "threat":row["labels"]["sunguard"]["threat"],
          "severity":row["labels"]["sunguard"]["severity"],
          "label_source":"AI_SILVER_SELF_LABELED_TRAIN_ONLY",
          "human_gold":False,
          "original_source_sha256":
              lock_x["sha256"] if row["id"].startswith("q15x-")
              else lock_a["source_sha256"],
        })
    if len({r["family_id"] for r in corpus})!=36:
        raise ValueError("RML05_PARTITION_CHANGED")
    return corpus,{
        "x_source_sha256":lock_x["sha256"],
        "aa_source_sha256":lock_a["source_sha256"],
        "source_checkpoint_sha256":CHECKPOINT_SHA,
        "verdict_order":verdicts,
    }

def write(cika,out):
    out=Path(out)
    manifest=out.with_suffix(".manifest.local.json")
    if out.exists() or manifest.exists():
        raise FileExistsError("RML05_FROZEN_TOKEN_CORPUS_NO_OVERWRITE")
    corpus,src=load_train(cika)
    blob=("\n".join(_canonical(v) for v in corpus)+"\n").encode("utf-8")
    hash_=hashlib.sha256(blob).hexdigest()
    details={
        "schema":"rudy.rml05.q15-ai-silver-tokenized-train-only.v1",
        "records":len(corpus),
        "train":len(corpus),"dev":0,"test":0,
        "families":len({r["family_id"] for r in corpus}),
        "languages":dict(Counter(r["language"] for r in corpus)),
        "source_kind":dict(Counter(r["kind"] for r in corpus)),
        "verdict_counts":dict(Counter(r["verdict"] for r in corpus)),
        "min_tokens":min(r["n_tokens"] for r in corpus),
        "max_tokens":max(r["n_tokens"] for r in corpus),
        "corpus_sha256":hash_,
        "data_provenance":src,
        "original_text_excluded_from_native_artifact":True,
        "source_author_and_labeler":"AI (same AI)",
        "human_gold":False,
        "independent_evaluation":False,
        "complete_native_tokenizer":False,
        "complete_native_22layer_training":False,
        "production_approved":False,
        "release_decision":"NO_GO",
    }
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("xb") as f:f.write(blob)
    with manifest.open("x",encoding="utf-8") as f:json.dump(details,f,indent=2)
    print(json.dumps(details,indent=2))
    return details

def read(out):
    out=Path(out)
    manifest=json.loads(out.with_suffix(".manifest.local.json").read_text(encoding="utf-8"))
    if checksum(out)!=manifest["corpus_sha256"]:
        raise ValueError("RML05_TRAIN_CORPUS_HASH_DRIFT")
    rows=[json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x]
    if (len(rows)!=432 or any(r["split"]!="train" or r["human_gold"] for r in rows)
        or len({r["family_id"] for r in rows})!=36):
        raise ValueError("RML05_TRAIN_CORPUS_VERIFICATION_FAILED")
    return rows,manifest

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cika",required=True)
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    write(args.cika,args.out)
