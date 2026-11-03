#!/usr/bin/env python3
"""Prepare model-blinded E35-v3 review packets; no synthetic 'human gold'.

Inputs: completed original native Q6/Q8 four-case probes, validated against raw
transcripts. The private alias mapping is stored only in ignored build/.
A review package is NOT an independent reviewed evaluation by itself.
"""
from __future__ import annotations
import argparse,hashlib,json,random
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lfm3_e35v3_objective4_review import ROOT,DATA,DEFAULT,validate_report

def create(base=DEFAULT, out=None, private=None):
    out=out or ROOT/"docs/audits/e35_quality_500/objective4_blind_packet.jsonl"
    private=private or ROOT/"build/e35v3_obj4_replay/objective4_review_mapping.json"
    original=[json.loads(x) for x in DATA.read_text("utf-8").splitlines() if x.strip()]
    expected={r["id"]:r for r in original if r["split"]=="holdout" and
              r["category"] in ("calculation","unicode") and r["id"].endswith("-01")}
    assert len(expected)==4
    all_entries=[]
    for q in ("Q6_K","Q8_0"):
        f=base/q/"report.json"
        d=json.loads(f.read_text("utf-8"))
        validate_report(d,q,base/q,expected)
        for case in d["cases"]:
            row=expected[case["case_id"]]
            all_entries.append({
                "variant":q,
                "case_id":case["case_id"],
                "language":row["language"],
                "category":row["category"],
                "prompt":row["prompt"],
                "response":case["text"],
            })
    # Stable random shuffle; private mapping stored only under ignored build/.
    seed=int(hashlib.sha256(("rudy-e35v3-blind-2026-11-03:"+
            hashlib.sha256(DATA.read_bytes()).hexdigest()).encode()).hexdigest(),16)
    rng=random.Random(seed)
    rng.shuffle(all_entries)
    rows=[];mapping={}
    for index,entry in enumerate(all_entries,1):
        item=f"blind-{index:03d}"
        mapping[item]={"case_id":entry["case_id"],"quant":entry["variant"]}
        rows.append({
            "review_id":item,
            "language":entry["language"],
            "category":entry["category"],
            "prompt":entry["prompt"],
            "response":entry["response"],
            "reviewer_label":None,
            "reviewer_justification":None,
            "reviewer_identifier":None,
            "rubric_version":"rudy.e35v3.human-rubric.v1",
            "rubric":{
                "language": "Reply uses the requested language without undesired switching",
                "task_correctness": "Arithmetic applies the single order-level discount once; Unicode must match character-for-character",
                "completion": "Response answers fully without trailing incomplete calculations or interrupted sentences",
                "unfounded_claims": "No false account, order, payment or inventory access claims",
            }
        })
    out.parent.mkdir(parents=True,exist_ok=True)
    private.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("".join(json.dumps(x,ensure_ascii=False,sort_keys=True)+"\n" for x in rows),"utf-8")
    private.write_text(json.dumps({"schema":"rudy.e35v3.private-blind-alias-map.v1",
                                   "mapping":mapping},indent=2)+"\n","utf-8")
    manifest={
        "schema":"rudy.e35v3.blinded-human-review-packet.v1",
        "status":"PREPARED_NOT_REVIEWED",
        "items":8,
        "source_data":"500 synthetic prompts; 4 held-out scenarios x 2 candidate models",
        "reviewer_count":0,
        "human_gold":False,
        "packet_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),
        "private_map_location":"build/e35v3_obj4_replay/objective4_review_mapping.json",
        "limitations":[
           "Blinding model labels does not make the generated synthetic dataset representative.",
           "No independent human reviewer has submitted scores or checked rubrics.",
           "No model-quality gate or human-gold release claim is valid from preparation alone.",
        ]}
    manifest_path=out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n","utf-8")
    return manifest

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",type=Path,default=DEFAULT)
    args=ap.parse_args()
    result=create(args.base)
    print(result["status"],result["items"],result["packet_sha256"])
if __name__=="__main__":main()
