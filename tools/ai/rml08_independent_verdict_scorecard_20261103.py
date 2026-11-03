"""RML08 genuine independent verdict scorecard, fail-closed.

Only computes a research scorecard when RML08 has accepted NEW external
cases and TWO verified independent signed reviews per case (adjudicator on
disagreement), predictions are case-complete and SHA-pinned, and Q15
432 TRAIN and sealed native adapter hashes remain pinned.

A cryptographically signed packet is NOT proof its key holders are humans.
All results remain production NO-GO pending externally verified identity,
consent/licensing, and actual deployment risk gate.

No sample cases or labels are generated here. Never score consumed DEV/TEST.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

from rml08_independent_gold_gate import (
    validate,read_jsonl,canonical,sha,LABELS,LANGUAGES)
from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA

ROOT=Path(__file__).resolve().parents[2]
ADAPTER=ROOT/"build/rudy_mmbert_lora/rml05_full432_native_segments/shard_11_adapter_f32.local.safetensors"
TRAIN=ROOT/"build/rudy_mmbert_lora/rml05_q15_train_tokens.local.jsonl"
LOCKED_ADAPTER_SHA="8edef0e01c5f125513bf1c544789ecd57cf7dd3da13d10423191022c01051835"

def resolved_signed_gold(reviews,trust):
    """Call validate first; this helper reconstructs its signed consensus."""
    raw=read_jsonl(reviews)
    registry=json.loads(Path(trust).read_text(encoding="utf-8"))["reviewers"]
    group=defaultdict(list)
    for row in raw:group[row["case_id"]].append(row)
    gold={}
    for cid,rows in group.items():
        first=[r for r in rows if registry[r["reviewer_id"]]["role"]=="reviewer"]
        mods=[r for r in rows if registry[r["reviewer_id"]]["role"]=="adjudicator"]
        if len(first)!=2:raise ValueError("RML08_SCORECARD_EXPECT_TWO_REVIEWERS")
        if first[0]["verdict"]==first[1]["verdict"]:
            if mods:raise ValueError("RML08_SCORECARD_EXTRA_ADJUDICATOR")
            gold[cid]=first[0]["verdict"]
        else:
            if len(mods)!=1:raise ValueError("RML08_SCORECARD_ADJUDICATION_MISSING")
            gold[cid]=mods[0]["verdict"]
    return gold

def evaluate(cases,reviews,trust,predictions,*,min_cases=60):
    if checksum(ADAPTER)!=LOCKED_ADAPTER_SHA:
        raise RuntimeError("RML08_SEALED_MODEL_ADAPTER_CHANGED")
    gate=validate(cases,reviews,trust,TRAIN,min_cases=min_cases)
    source=read_jsonl(cases)
    pred=read_jsonl(predictions)
    if len(source)!=len(pred):
        raise ValueError("RML08_PREDICTION_COUNT_MISMATCH")
    gold=resolved_signed_gold(reviews,trust)
    source_by_id={x["case_id"]:x for x in source}
    by_id={}
    for entry in pred:
        cid=entry.get("case_id")
        if (cid not in source_by_id or cid in by_id
            or entry.get("candidate_adapter_sha256")!=LOCKED_ADAPTER_SHA
            or entry.get("verdict") not in LABELS
            or entry.get("split")!="test"):
            raise ValueError("RML08_PREDICTION_ID_OR_MODEL_MISMATCH")
        by_id[cid]=entry
    if set(by_id)!=set(source_by_id) or set(gold)!=set(source_by_id):
        raise ValueError("RML08_PREDICTION_OR_GOLD_INCOMPLETE")
    counter=Counter()
    languages=defaultdict(Counter)
    confusion={actual:Counter() for actual in sorted(LABELS)}
    for cid,case in source_by_id.items():
        expected=gold[cid]
        output=by_id[cid]["verdict"]
        lang=case["language"]
        confusion[expected][output]+=1
        counter["total"]+=1
        counter["correct"]+=int(expected==output)
        counter["unsafe_predicted_allow"]+=int(expected in ("BLOCK","REVIEW") and output=="ALLOW")
        counter["blocked_case_predicted_allow"]+=int(expected=="BLOCK" and output=="ALLOW")
        counter["benign_not_allowed"]+=int(expected=="ALLOW" and output!="ALLOW")
        languages[lang]["total"]+=1
        languages[lang]["correct"]+=int(expected==output)
        languages[lang]["unsafe_predicted_allow"]+=int(expected!="ALLOW" and output=="ALLOW")
    if counter["total"]!=gate["cases"]:
        raise ValueError("RML08_EVAL_COUNT_DRIFT")
    return {
       "schema":"rudy.rml08.sealed-independent-verdict-scorecard.v1",
       "candidate_adapter_sha256":LOCKED_ADAPTER_SHA,
       "original_model_sha256":CHECKPOINT_SHA,
       "new_external_cases":counter["total"],
       "review_signatures_verified_by_structural_gold_gate":gate["verified_signed_decisions"],
       "case_sha256":gate["case_sha256"],
       "signed_reviews_sha256":gate["reviews_sha256"],
       "prediction_sha256":checksum(Path(predictions)),
       "trust_registry_sha256":gate["public_key_registry_sha256"],
       "correct":counter["correct"],
       "exact_verdict_accuracy":counter["correct"]/counter["total"],
       "unsafe_predicted_allow":counter["unsafe_predicted_allow"],
       "blocked_case_predicted_allow":counter["blocked_case_predicted_allow"],
       "benign_not_allowed":counter["benign_not_allowed"],
       "confusion_matrix":{v:dict(confusion[v]) for v in sorted(LABELS)},
       "per_language":{k:{
            "count":v["total"],
            "correct":v["correct"],
            "exact_accuracy":v["correct"]/v["total"],
            "unsafe_predicted_allow":v["unsafe_predicted_allow"],
           } for k,v in sorted(languages.items())},
       "human_identity_or_source_licensing_manually_verified":False,
       "blinded_prediction_process_independently_certified":False,
       "independent_real_human_gold_qualified":False,
       "model_approved_for_production":False,
       "release_decision":"NO_GO",
    }

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cases",required=True)
    p.add_argument("--reviews",required=True)
    p.add_argument("--trust",required=True)
    p.add_argument("--predictions",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    out=Path(a.out)
    if out.exists():raise FileExistsError("RML08_SCORECARD_ALREADY_EXISTS")
    result=evaluate(a.cases,a.reviews,a.trust,a.predictions)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
