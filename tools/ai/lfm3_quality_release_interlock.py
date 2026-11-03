#!/usr/bin/env python3
"""R8-E33/E35 fail-closed quality release interlock.

This script cannot issue a GO. Even when the preliminary numerical quality
gates improve, production release requires separate signed, independent
quality, target-host, isolation and clean-source validation.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lfm3_e33f_paired_diagnostic import inspect_gate
from lfm3_e35v3_objective4_review import compare

Q6=ROOT/"docs/audits/2026-11-03-rudy-lfm3-e33f-12case-distribution-gate.json"
Q8=ROOT/"docs/audits/2026-11-03-rudy-lfm3-e33f-12case-q8-distribution-gate.json"
PACKET=ROOT/"docs/audits/e35_quality_500/objective4_blind_packet.manifest.json"
DATA=ROOT/"docs/audits/e35_quality_500/e35-v3-500-synthetic.jsonl"

def digest(path:Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def decide() -> dict:
    models={}
    for quant,path in (("Q6_K",Q6),("Q8_0",Q8)):
        record=json.loads(path.read_text("utf-8"))
        inspect_gate(record) # validates 12 individual rows, locked gates, verdict
        top1=record["metrics"]["top1_matches"]
        required=record["predeclared_gates"]["top1_min_matches"]
        models[quant]={"matches":top1,"cases":12,"top1_min_matches":required,
                       "top1_qualified":top1>=required,"saved_verdict":record["status"],
                       "source_sha256":digest(path)}
    paired=compare() # validates all 8 native transcripts against provenance
    blind=json.loads(PACKET.read_text("utf-8"))
    if blind["status"]!="PREPARED_NOT_REVIEWED" or blind["human_gold"] is not False or blind["reviewer_count"]!=0:
        raise ValueError("unexpected unverified human-review metadata")
    return {
      "schema":"rudy.lfm3.e33f-e35-release-interlock.v1",
      "status":"NO_GO",
      "production_eligible":False,
      "quality_evidence_kind":"SYNTHETIC_DIAGNOSTIC",
      "independent_human_gold_verified":False,
      "top1_gates":models,
      "e35_objective4":{"cohort":"4 of 100 synthetic v3 holdout prompts per quant",
          "native_Q6":paired["objective"]["Q6_K"],
          "native_Q8":paired["objective"]["Q8_0"],
          "full_100case_scored":False,
          "blinded_review_pack":"PREPARED_NOT_REVIEWED",
          "human_reviewer_count":0},
      "e35_dataset_sha256":digest(DATA),
      "blocking_gates":[
         "E33-F Q6 top1 under original locked 10/12 minimum",
         "E33-F Q8 top1 under original locked 10/12 minimum",
         "E35 full-answer independent blind/human evaluation unavailable",
         "E34 real 4-vCPU/8-GiB production-host telemetry not certified",
         "E32 deadline/admission, E36/E37 isolation and E38 clean-source regressions pending"],
      "limitations":[
        "This safety interlock cannot issue production GO even if future quality scores improve.",
        "Independent human review and operational certification must be verified by separate sign-off."
      ]
    }

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=ROOT/"docs/audits/2026-11-03-rudy-lfm3-e33f-e35-release-interlock-no-go.json")
    p.add_argument("--require-go",action="store_true",
                   help="Fail the CI command whenever production release is not eligible")
    args=p.parse_args()
    report=decide()
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n","utf-8")
    print("QUALITY_RELEASE_INTERLOCK",report["status"],"Q6",report["top1_gates"]["Q6_K"]["matches"],
          "Q8",report["top1_gates"]["Q8_0"]["matches"],flush=True)
    return 1 if args.require_go and not report["production_eligible"] else 0

if __name__=="__main__":raise SystemExit(main())
