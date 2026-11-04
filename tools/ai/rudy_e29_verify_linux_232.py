#!/usr/bin/env python3
"""Independent E29 Linux full-registry verification (three process shards).

All inputs must be produced *after* building the E29 Linux cgroup resolver.
A clean-tree or production cgroup certification is intentionally not claimed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

SHARDS=((1,222),(223,223),(224,232))
def check_regular(item: Path,lo: int,hi: int) -> tuple[dict,bytes,str]:
    doc=json.loads(item.read_text(encoding="utf-8"))
    expected=hi-lo+1
    required={
        "status":"PASS","exit_code":0,"timed_out":False,
        "requested_range":[str(lo),str(hi)],
        "executed_suite_count":expected,"passed_suite_count":expected,
        "failed_suite_names":[],
    }
    for key,value in required.items():
        if doc.get(key)!=value:
            raise ValueError(f"{item}: {key}: {doc.get(key)!r} != {value!r}")
    log=Path(doc["log_path"])
    payload=log.read_bytes()
    return doc,payload,str(log.resolve())

def check_log(payload: bytes,expected: int) -> None:
    hit=re.search(
        rb"Overall Result\s*:\s*ALL\s+(\d+)\s+TEST SUITES PASSED SUCCESSFULLY",
        payload)
    if not hit or int(hit.group(1))!=expected:
        raise ValueError(f"Missing raw {expected}-suite success footer")
    if b"FAILED test" in payload:
        raise ValueError("Raw log contains suite failure")

def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first",type=Path,required=True)
    p.add_argument("--full-223-log",type=Path,required=True)
    p.add_argument("--last",type=Path,required=True)
    p.add_argument("--phase",choices=("E29","E30"),default="E29")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    first, first_bytes, first_log=check_regular(a.first,1,222)
    last, last_bytes, last_log=check_regular(a.last,224,232)
    midbytes=a.full_223_log.resolve(strict=True).read_bytes()
    check_log(first_bytes,222)
    check_log(midbytes,1)
    check_log(last_bytes,9)
    if b"[SKIP]" in midbytes: raise ValueError("Actual BitNet GGUF was skipped")
    for term in [
        b"BitNet 30-Layer Forward & Prompt Prefill Parity",
        b"R5 P1-G2 truncation defense",
        b"R5 P1-G3 detokenizer feed failure",
        b"R5 P1-G4 transactional callback abort",
        b"Native Inference Runtime Suite: ALL ASSERTIONS PASSED",
        b"<<< [1/1] PASSED testNativeInferenceSuite",
    ]:
        if term not in midbytes:
            raise ValueError(f"Missing full suite #223 marker: {term!r}")
    if b"<<< [8/9] PASSED testNativeLFM3OfficialTraceSuite" not in last_bytes:
        raise ValueError("Actual LFM3 official trace suite did not pass")
    if b"[SKIP] GGUF" in last_bytes:
        raise ValueError("Model fixture was skipped in LFM3 tail")
    records=[]
    for (lo,hi),raw,name in zip(SHARDS,
        [first_bytes,midbytes,last_bytes],
        [first_log,str(a.full_223_log.resolve()),last_log]):
        records.append({
            "range":[lo,hi],"passed":hi-lo+1,"log":name,
            "log_sha256":hashlib.sha256(raw).hexdigest(),
            "raw_runner_footer_verified":True,
        })
    report={
        "status":f"PASS_232_LINUX_{a.phase}_IN_THREE_PROCESSES",
        "passed":232,"failed":0,"processes":3,
        "full_unpartitioned_suite_223_pass":True,
        "is_monolithic_232_suite_execution":False,
        "is_clean_tree_ci_certification":False,
        "is_instabox_4vcpu_8gib_certification":False,
        "native_model_oracle":True,
        "source_revision": "dirty working tree; exact compiled source snapshot not independently certified",
        "full_223_exit_code_captured_independently": False,
        "full_223_status_evidence": "raw successful suite footer, explicit PASS assertion and finished process",
        "run_configuration":"BitNet fullblock=1 parallel workers=4 CPU budget=4, LFM3 official GGUF present",
        "shards":records
    }
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":report["status"],"passed":232,
        "full_unpartitioned_223":True,"output":str(a.output)}))
    return 0

if __name__=="__main__":
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError) as e:
        print(f"E29 VERIFICATION FAILED: {e}",file=sys.stderr)
        raise SystemExit(1)
