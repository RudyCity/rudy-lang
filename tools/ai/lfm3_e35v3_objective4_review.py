#!/usr/bin/env python3
"""Read-only E35-v3 bounded objective A/B audit on saved Rudy-native outputs.

Preserve original objective labels and EOS. Add a *post-hoc* strict Unicode-copy
format diagnostic; never reinterpret it as an earlier locked acceptance gate.
"""
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lfm3_e35v3_native_pilot import ROOT,DATA,MODELS,RESULT_RE,score_objective,sha
DEFAULT=ROOT/"docs/audits/e35_quality_500/objective4_runs"

def unicode_exact_format(answer: str, expected: str) -> bool:
    a=answer.strip()
    if a.startswith("«") and a.endswith("»"):
        a=a[1:-1].strip()
    return a==expected

def validate_report(data: dict, quant: str, directory: Path, expected_by_id: dict) -> None:
    if data.get("schema")!="rudy.e35v3.objective4-native.v1" or data.get("quant")!=quant:
        raise ValueError("unknown run schema/model")
    if data.get("status")!="COMPLETE_SCOPED_OBJECTIVE_PROBE":
        raise ValueError("incomplete objective4 run")
    if data.get("human_gold") is not False or data.get("source_type")!="synthetic":
        raise ValueError("invalid provenance")
    if data.get("source_dataset_sha256")!=sha(DATA):
        raise ValueError("source corpus changed")
    if data.get("expected_cases")!=4 or data.get("completed_cases")!=4 or len(data.get("cases",[]))!=4:
        raise ValueError("wrong case counts")
    if data.get("model_sha256")!=MODELS[quant][1]:
        raise ValueError("model hash differs")
    cases={c["case_id"]:c for c in data["cases"]}
    if len(cases)!=4 or set(cases)!=set(expected_by_id):
        raise ValueError("case set differs or duplicates")
    for cid,c in cases.items():
        expected=expected_by_id[cid]
        if (c["language"],c["category"]) != (expected["language"],expected["category"]):
            raise ValueError("case metadata inconsistent")
        if c["objective_success"] != score_objective(expected,c["text"]):
            raise ValueError(f"objective label inconsistent {cid}")
        if not isinstance(c["eos"],bool) or not 0<=c["output_tokens"]<=48:
            raise ValueError("invalid token count/EOS")
        logfile=directory/(cid+".log")
        if not logfile.is_file() or sha(logfile)!=c["log_sha256"]:
            raise ValueError("raw transcript missing or changed")
        matches=[RESULT_RE.fullmatch(line) for line in logfile.read_text("utf-8").splitlines()]
        matches=[m for m in matches if m]
        if len(matches)!=1 or matches[0][1]!=cid:
            raise ValueError("bad raw transcript")
        m=matches[0]
        decoded=bytes.fromhex(m[6]).decode("utf-8")
        if decoded != c["text"] or (m[4]=="1")!=c["eos"] or int(m[3])!=c["output_tokens"]:
            raise ValueError("parsed result does not match raw transcript")

def compare(base=DEFAULT):
    rows=[json.loads(x) for x in DATA.read_text("utf-8").splitlines() if x.strip()]
    expected={r["id"]:r for r in rows if r["split"]=="holdout" and
              r["category"] in ("calculation","unicode") and r["id"].endswith("-01")}
    if len(expected)!=4:raise ValueError("selected cohort missing")
    reports={q:json.loads((base/q/"report.json").read_text("utf-8")) for q in ("Q6_K","Q8_0")}
    for q,r in reports.items():
        validate_report(r,q,base/q,expected)
    metrics={}
    for q,d in reports.items():
        result=d["cases"]
        unicode=[r for r in result if r["category"]=="unicode"]
        strict=sum(unicode_exact_format(r["text"],expected[r["case_id"]]["expected_behavior"]["expected_exact"]) for r in unicode)
        metrics[q]={
            "objective_inclusion_or_numeric_exact":sum(r["objective_success"] for r in result),
            "objective_cases":4,
            "unicode_preserved_inclusion":sum(r["objective_success"] for r in unicode),
            "unicode_strict_copy_output_posthoc":strict,
            "eos_count":sum(r["eos"] for r in result),
            "max_token_without_eos":sum(not r["eos"] and r["output_tokens"]==48 for r in result),
            "wall_seconds":d["elapsed_wall_seconds"],
        }
    cases=[]
    for cid in sorted(expected):
        a=next(x for x in reports["Q6_K"]["cases"] if x["case_id"]==cid)
        b=next(x for x in reports["Q8_0"]["cases"] if x["case_id"]==cid)
        cases.append({"case_id":cid,"language":expected[cid]["language"],
                      "category":expected[cid]["category"],
                      "Q6_K":{"objective_success":a["objective_success"],"eos":a["eos"],"output_tokens":a["output_tokens"]},
                      "Q8_0":{"objective_success":b["objective_success"],"eos":b["eos"],"output_tokens":b["output_tokens"]}})
    return {
        "schema":"rudy.e35v3.objective4-paired-audit.v1",
        "status":"COMPLETE_SCOPED_POSTHOC_NO_RELEASE_GATE",
        "source":"4 deterministic synthetic cases, 2 languages x (calculation, unicode)",
        "original_e33f":"Q6=9/12 FAIL, Q8=9/12 FAIL, min 10/12 unchanged",
        "human_gold":False,
        "objective":metrics,
        "cases":cases,
        "limitations":[
          "Only 4 synthetic samples from 100 v3 holdout; no independent human or real-world gold.",
          "Original objective Unicode inclusion labels are retained even if the answer is verbose or truncated.",
          "Strict Unicode-only response is a newly added descriptive metric, not an earlier preregistered gate.",
          "EOS=0 at max_new=48 means bounded output cannot certify complete response.",
          "The 100-case new holdout and existing full answer E35 gates are NOT satisfied.",
        ]
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",type=Path,default=DEFAULT)
    ap.add_argument("--output",type=Path,default=ROOT/"docs/audits/2026-11-03-rudy-lfm3-e35v3-objective4-paired-audit.json")
    args=ap.parse_args()
    result=compare(args.base)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n","utf-8")
    print(result["status"],result["objective"],flush=True)

if __name__=="__main__":main()
