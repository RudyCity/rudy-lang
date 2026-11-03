#!/usr/bin/env python3
"""RML22 strict dual-suite no-cherrypick release gate.

Immutable multi-length (256, 512) FP32 final-hidden and all-head parity from
frozen + unseen synthetic cases; requires independent PyTorch oracle and
signed independent human review before any Q15 model release.
This script computes evidence status; it does not train or produce gold.
"""
import argparse, hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
MODEL_SHA="cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6"
THRESHOLD=1e-3
RECEIPTS={
 "baseline_frozen":"build/rml12-mmbert/full-forward-parity-256-512.json",
 "baseline_unseen":"build/rml22-parity/seed8112026-baseline-256-512.json",
 "candidate_frozen":"build/rml21-parity/f64-f32gelu-256-512.json",
 "candidate_unseen":"build/rml22-parity/seed8112026-f64f32gelu-256-512.json",
}
GOLD="docs/audits/2026-11-03-rudy-rml16-q15-independent-gold-gate-status.json"
CANDIDATE_SRC="build/rml21-parity/f64-f32gelu/src/forward.rs"
ORIGINAL_SRC="src/ai/native/mmbert_safetensors/src/forward.rs"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(name, rel):
    path=ROOT/rel
    if not path.is_file():raise RuntimeError("MISSING_REQUIRED_RECEIPT: "+str(path))
    d=json.loads(path.read_text(encoding="utf-8"))
    if d.get("model_sha256")!=MODEL_SHA or d.get("independent_torch_oracle") is not True or d.get("native_python_runtime_fallback") is not False:
        raise RuntimeError("INDEPENDENT_ORACLE_OR_MODEL_INVALID: "+name)
    result=d.get("results",[])
    if sorted(x.get("sequence_len") for x in result)!=[256,512]:
        raise RuntimeError("UNEXPECTED_SEQUENCE_SET: "+name)
    rows=[]
    for t in result:
        threshold=t.get("threshold_fp32_final")
        if threshold!=THRESHOLD:raise RuntimeError("THRESHOLD_CHANGED: "+name)
        error=t.get("maxabs_final")
        head=t.get("maxabs_head")
        if not (isinstance(error,(int,float)) and isinstance(head,(int,float)) and error>=0 and head>=0):
            raise RuntimeError("INVALID_NUMERIC_PARITY_METRIC: "+name)
        passed=error<=THRESHOLD and head<=THRESHOLD
        if t.get("pass") is not passed:raise RuntimeError("RECEIPT_METRIC_MISMATCH: "+name)
        rows.append({"length":t["sequence_len"],"hidden_maxabs":error,
                     "head_maxabs":head,"pass":passed})
    return {"path":rel,"sha256":sha(path),"rows":rows,"both_pass":all(t["pass"] for t in rows)}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"docs/audits/2026-11-03-rudy-rml22-strict-parity-release-gate.json")
    args=parser.parse_args()
    out=args.out if args.out.is_absolute() else ROOT/args.out
    if out.exists():raise RuntimeError("IMMUTABLE_GATE_RECEIPT_ALREADY_EXISTS")
    tests={name:verify(name,rel) for name,rel in RECEIPTS.items()}
    gold_path=ROOT/GOLD
    gold=json.loads(gold_path.read_text(encoding="utf-8"))
    gold_ready=(gold.get("external_case_count",0)>=60
                and gold.get("independent_safety_evaluation_complete") is True
                and gold.get("two_independent_real_human_reviewers_verified") is True
                and gold.get("independent_adjudicator_verified") is True
                and gold.get("provenance_licensing_consent_verified") is True
                and gold.get("independent_blind_model_predictions_verified") is True)
    candidate_numeric_ready=tests["candidate_frozen"]["both_pass"] and tests["candidate_unseen"]["both_pass"]
    # Separate model and runtime gates. This scorecard does not certify GPU
    # residency, true driver OOM, clean-current-source 232 CI or any human identity.
    report={
      "schema":"rudy.rml22.mmbert-strict-no-cherrypick-parity-gate.v1",
      "model_sha256":MODEL_SHA,
      "fp32_hidden_abs_tolerance":THRESHOLD,
      "fp32_head_abs_tolerance":THRESHOLD,
      "thresholds_changed":False,
      "must_pass_both_frozen_and_unseen":True,
      "tested_sequence_lengths":[256,512],
      "candidate_src_sha256":sha(ROOT/CANDIDATE_SRC),
      "original_main_src_sha256":sha(ROOT/ORIGINAL_SRC),
      "candidate_matches_original_source":sha(ROOT/CANDIDATE_SRC)==sha(ROOT/ORIGINAL_SRC),
      "candidate_numerics_ready":candidate_numeric_ready,
      "tested":tests,
      "human_gold_receipt":{"path":GOLD,"sha256":sha(gold_path),
          "external_case_count":gold.get("external_case_count"),
          "signed_review_count":gold.get("independent_signed_review_count"),
          "independent_safety_ready":gold_ready},
      "full_gpu_residency_certified":False,
      "real_driver_oom_and_recovery_certified":False,
      "clean_current_source_232_certified":False,
      "technical_runtime_release":"NO_GO",
      "q15_model_release":"NO_GO",
      "reason":"STRICT_256_512_FROZEN_AND_UNSEEN_GATES_FAILED" if not candidate_numeric_ready else "OTHER_REQUIRED_RELEASE_GATES_MISSING"
    }
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf8") as f:json.dump(report,f,indent=2);f.write("\n")
    print(json.dumps({"candidate_numerics_ready":candidate_numeric_ready,
       "cases":{k:[(t["length"],t["hidden_maxabs"],t["pass"]) for t in v["rows"]] for k,v in tests.items()},
       "technical_runtime_release":"NO_GO","q15_model_release":"NO_GO"},indent=2))
    return 0 if candidate_numeric_ready and gold_ready and report["full_gpu_residency_certified"] and report["clean_current_source_232_certified"] else 2
if __name__=="__main__":
    raise SystemExit(main())
