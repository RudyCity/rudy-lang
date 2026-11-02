#!/usr/bin/env python3
"""Independently certify a full 232-suite registry by three exact shards.

This proves 232/232 registered suites passed across three bounded process
executions of the same frozen test binary. It does NOT claim a monolithic
232-suite invocation, clean checkout, or performance certification.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

RANGES = ((1,222),(223,223),(224,232))
TOTAL = 232

def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards",required=True,nargs=3,type=Path)
    p.add_argument("--diagnostic-evidence",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()

    reports=[]
    for i, file in enumerate(args.shards):
        data=json.loads(file.resolve(strict=True).read_text(encoding="utf-8"))
        lo,hi=RANGES[i]
        if data.get("status")!="PASS" or data.get("exit_code")!=0:
            raise ValueError(f"Shard {lo}-{hi} did not pass")
        if data.get("timed_out") is not False:
            raise ValueError(f"Shard {lo}-{hi} timed out")
        if [str(lo),str(hi)]!=data.get("requested_range"):
            raise ValueError(f"Wrong suite range {lo}-{hi}")
        if data.get("executed_suite_count")!=hi-lo+1 or data.get("passed_suite_count")!=hi-lo+1:
            raise ValueError(f"Missing suites in shard {lo}-{hi}")
        if data.get("failed_suite_names") or "PASSED SUCCESSFULLY" not in (data.get("final_summary") or ""):
            raise ValueError(f"Missing success footer {lo}-{hi}")
        log=Path(data.get("log_path","")).resolve(strict=True)
        log_bytes=log.read_bytes()
        if b"Overall Result" not in log_bytes or b"FAILED test" in log_bytes:
            raise ValueError(f"Bad log {log}")
        reports.append({
            "range":[lo,hi],"count":data["passed_suite_count"],
            "elapsed_seconds":data["elapsed_seconds"],
            "log":str(log),"sha256_log":hashlib.sha256(log_bytes).hexdigest()
        })

    diagnostic=json.loads(args.diagnostic_evidence.resolve(strict=True).read_text(encoding="utf-8"))
    if diagnostic.get("status")!="ALL_NINE_DIAGNOSTIC_PARTITIONS_PASS" or len(diagnostic.get("partitions",[]))!=9:
        raise ValueError("The nine independent real-GGUF BitNet partitions are not fully verified")
    if diagnostic.get("is_unpartitioned_suite_223_pass") is not False:
        raise ValueError("The diagnostic evidence mislabels suite 223")
    if sum(r["count"] for r in reports)!=TOTAL:
        raise ValueError("Suite count not exactly 232")
    summary={
        "status":"PASS_ALL_232_SUITES_IN_THREE_PROCESSES",
        "passed_suite_count":232,
        "failed_suite_count":0,
        "processes":3,
        "is_monolithic_232_suite_execution":False,
        "is_clean_tree_ci_certification":False,
        "is_production_performance_certification":False,
        "inference_mode":"RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32=4; RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32=1",
        "suite_shards":reports,
        "sum_elapsed_seconds":round(sum(r["elapsed_seconds"] for r in reports),3),
        "bitnet_nine_diagnostic_manifest":str(args.diagnostic_evidence.resolve()),
        "bitnet_nine_diagnostic_elapsed_seconds":diagnostic["elapsed_seconds_sum"],
    }
    dst=args.output.resolve()
    dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({
        "status":summary["status"],
        "passed_suite_count":232,
        "sum_elapsed_seconds":summary["sum_elapsed_seconds"],
        "monolithic":False,
        "output":str(dst)
    }))
    return 0

if __name__=="__main__":
    try: raise SystemExit(main())
    except (KeyError,ValueError,OSError) as e:
        print("E26 SHARD VERIFICATION FAILED:",e,file=sys.stderr)
        raise SystemExit(1)
