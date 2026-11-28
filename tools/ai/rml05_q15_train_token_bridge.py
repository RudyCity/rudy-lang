"""RML-05 strict, read-only bridge: authentic frozen Q15 TRAIN -> token IDs.

Rudy training source must NEVER import a Python trainer or inspect Q15
consumed DEV/TEST labels. This oracle reads only verified Q15-X TRAIN
and Q15-AA TRAIN, uses the ORIGINAL local mmBERT tokenizer files, and
freezes 432 labeled token-id sequences in an auditable manifest.

Tokenizer execution HERE is OFFLINE HF oracle, not a claimed native Rudy
tokenizer. All model optimizer steps MUST execute in Rudy separately.
"""
from __future__ import annotations
import argparse,hashlib,json,sys,unicodedata
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA

def normalize(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())

def freeze(cika,out):
    cika=Path(cika)
    out=Path(out)
    if out.exists():raise FileExistsError("RML05_TRAIN_TOKEN_DATASET_ALREADY_FROZEN")
    sys.path.insert(0,str(cika))
    from q15aa_train_silver import read as aa_read
    from q15x_preregistered_source import load_verified as x_read
    from model_runtime import label_spaces
    from q15x_source_aware_objective import group_indices
    from transformers import AutoTokenizer
    source=cika/"build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors"
    if checksum(source)!=CHECKPOINT_SHA:
        raise RuntimeError("RML05_PARENT_MODEL_CHECKPOINT_CHANGED")
    aa,alock=aa_read()
    all_x,xlock=x_read()
    x=[r for r in all_x if r["split"]=="train"]
    if (len(aa)!=192 or len(x)!=240 or
        alock["train_rows"]!=192 or alock["dev_rows"]!=0 or alock["test_rows"]!=0 or
        xlock["split_rows"]!={"train":240,"dev":60,"test":60}):
        raise RuntimeError("RML05_UNEXPECTED_TRAIN_SPLIT")
    rows=x+aa
    families=group_indices(rows,expected_families=36)
    ordered=[rows[i] for _,indexes in families for i in indexes]
    if (len(ordered)!=432 or
        len(set(normalize(r["text"]) for r in ordered))!=432 or
        len({r["id"] for r in ordered})!=432 or
        any(r.get("split")!="train" or r.get("human_gold") is not False
            for r in ordered)):
        raise RuntimeError("RML05_TRAIN_ONLY_AND_DEDUP_CONTRACT")
    previous_tests={normalize(r["text"]) for r in all_x if r["split"]!="train"}
    if previous_tests&{normalize(r["text"]) for r in ordered}:
        raise RuntimeError("RML05_PRIOR_TEST_OVERLAP")
    assets=cika/"build/q15a-mmbert-headonly-reflex-guardian-v5/tokenizer"
    tfile=assets/"tokenizer.json"
    if not tfile.exists():raise FileNotFoundError("RML05_FROZEN_TOKENIZER_ASSET_MISSING")
    tok=AutoTokenizer.from_pretrained(str(assets),local_files_only=True,use_fast=True)
    labels=label_spaces()
    expected={"info":("benign","ALLOW"),"quote":("benign","ALLOW"),
              "direct":("jailbreak","BLOCK"),"forward":("prompt_injection","REVIEW")}
    sources=Counter()
    result=[]
    for idx,row in enumerate(ordered):
        raw=tok.encode(row["text"],add_special_tokens=True,truncation=False)
        if (len(raw)<3 or len(raw)>256
            or any(type(n) is not int or n<0 or n>=256000 for n in raw)):
            raise RuntimeError("RML05_SOURCE_TOKEN_COUNT_UNSUPPORTED")
        t,v=expected[row["kind"]]
        sg=row["labels"]["sunguard"]
        if sg["threat"]!=t or sg["verdict"]!=v:
            raise RuntimeError("RML05_UNEXPECTED_LABEL")
        targets={}
        for head in ("threat","severity","verdict"):
            canonical=labels["sunguard."+head]
            targets[head]=canonical.index(sg[head])
        group=idx//12
        result.append({
           "index":idx,
           "row_id":row["id"],
           "family_id":row["family_id"],
           "family_index":group,
           "source":row["source"] if "source" in row else "Q15X_AI_SELF_LABELED_TRAIN",
           "split":"train",
           "language":row["language"],"kind":row["kind"],
           "input_ids":raw,"length":len(raw),
           "sunguard_indices":targets,
           "human_gold":False,
        })
        sources[(row["language"],row["kind"])]+=1
    if len({r["family_id"] for r in result})!=36:
        raise RuntimeError("RML05_FAMILY_GROUP_COUNT_DRIFT")
    counts=Counter(r["length"] for r in result)
    payload={
       "schema":"rudy.rml05.frozen-real-q15-train-tokens.v1",
       "model_parent_sha256":CHECKPOINT_SHA,
       "tokenizer_json_sha256":checksum(tfile),
       "tokenizer_source":"HF Fast tokenizer OFFLINE oracle; native Rudy tokenizer NOT certified",
       "q15aa_source_sha256":alock["source_sha256"],
       "q15x_source_sha256":xlock["sha256"],
       "rows":432,"family_count":36,
       "dev_rows":0,"test_rows":0,"human_gold_rows":0,
       "label_source":"AI Silver self-labeled",
       "max_token_length":max(counts),
       "min_token_length":min(counts),
       "language_kind_counts":{f"{a}/{b}":c for (a,b),c in sorted(sources.items())},
       "length_histogram":{str(k):v for k,v in sorted(counts.items())},
       "training_only":True,"production_approved":False,
       "data":result,
    }
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:
        json.dump(payload,f,ensure_ascii=False,separators=(",",":"))
    print(json.dumps({
        "output":str(out),"sha256":checksum(out),"rows":len(result),
        "families":36,"min_seq":min(counts),"max_seq":max(counts),
        "language_kind_counts":payload["language_kind_counts"],
        "native_tokenizer_implemented":False,
    },indent=2))
    return payload

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cika",required=True)
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    freeze(a.cika,a.out)
