#!/usr/bin/env python3
"""E28 independent Linux/WLS Rudy 232-suite evidence verifier.

Confirms exact 3-way suite coverage and a non-skipped, unpartitioned BitNet
#223; records optional skips in other suites without hiding them.
Does not certify clean CI, production cloud quotas, or one monolithic run.
"""
import argparse
import hashlib
import json
import pathlib
import re
import sys

def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default=".",type=pathlib.Path)
    p.add_argument("--output",required=True,type=pathlib.Path)
    a=p.parse_args()
    root=a.root.resolve()
    audit=root/"docs"/"audits"
    paths=[
        (1,222,audit/"2026-11-02-rudy-e28-linux-suites-1-222.json"),
        (223,223,audit/"2026-11-02-rudy-e28-linux-full-suite-223.json"),
        (224,232,audit/"2026-11-02-rudy-e28-linux-suites-224-232-standard-trace.json")
    ]
    records=[]
    for lo,hi,source in paths:
        data=json.loads(source.read_text(encoding="utf-8"))
        n=hi-lo+1
        if data.get("status")!="PASS" or data.get("exit_code")!=0:
            raise ValueError(f"Failed status in {source}")
        log=audit/f"2026-11-02-rudy-e28-linux-full-suite-223.log" if lo==223 else (
            root/data["log_path"])
        log=log.resolve(strict=True)
        body=log.read_bytes()
        raw=re.findall(rb"Overall Result\s*:\s*ALL (\d+) TEST SUITES PASSED SUCCESSFULLY",body)
        if not raw or int(raw[-1])!=n:
            raise ValueError(f"Invalid raw success footer {lo}-{hi}")
        skips=re.findall(rb"\[SKIP\][^\r\n]*",body)
        if lo==223:
            assert data.get("is_unpartitioned_native_suite_223_run") is True
            assert data.get("no_skipped_fixture") is True
            assert data.get("all_required_markers_present") is True
            assert data.get("log_sha256")==hashlib.sha256(body).hexdigest()
            if skips:
                raise ValueError("BitNet #223 fixture was skipped")
            for name in ("BitNet 30-Layer Forward & Prompt Prefill Parity",
                         "R5 P1-G4 transactional callback abort",
                         "Native Inference Runtime Suite: ALL ASSERTIONS PASSED"):
                if name.encode() not in body:
                    raise ValueError(f"Missing real-model marker: {name}")
        else:
            if (data.get("requested_range")!=[str(lo),str(hi)] or
                data.get("executed_suite_count")!=n or
                data.get("passed_suite_count")!=n or
                data.get("timed_out") is not False):
                raise ValueError(f"Runner mismatch {lo}-{hi}")
        records.append({
            "suite_range":[lo,hi],"executed":n,"passed":n,
            "log":str(log),"sha256":hashlib.sha256(body).hexdigest(),
            "optional_internal_skips":[s.decode("utf-8",errors="replace") for s in skips],
            "runner_elapsed_seconds":data.get("elapsed_seconds") if lo!=223 else None,
            "runner_elapsed_seconds_linux_log":float(re.search(
                rb"PASSED testNativeInferenceSuite \(([0-9.]+) ms\)",body).group(1))/1000
                if lo==223 else None
        })
    assert sum(x["passed"] for x in records)==232
    report={
        "status":"PASS_232_REGISTERED_SUITES_THREE_LINUX_PROCESSES",
        "passed":232,"failed":0,"processes":3,
        "is_single_232_suite_run":False,
        "is_clean_tree_ci":False,
        "is_instabox_4vcpu_8gib_certification":False,
        "bitnet_223_no_skips":True,
        "optional_skips_elsewhere":sum(len(x["optional_internal_skips"]) for x in records),
        "linux_binary_sha256_verified_via_wsl":"de2dd839103c207168df43139b3288cfff63a0ad7290b27823e1891d92b33b3d",
        "linux_binary_provenance_note":"WSL GCC Release /tmp/rudy-e28-linux-build/rudy_test, dirty source tree, built after pkg-registry portability fix",
        "flags":"RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32=4; RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32=1; RUDY_BITNET_PARALLEL_CPU_BUDGET=4; LFM3_GGUF_PATH points to ext4 staging",
        "limitations":[
            "The 1-222 range includes optional fixture skips, individually reported.",
            "The 223 and LFM3 model fixture paths are temporary WSL ext4 copies of real files.",
            "The three suite ranges were run independently, not in one monolithic invocation.",
            "WSL and host CPU quota/affinity are not production InstaBox certification.",
            "The source tree was dirty; binary is frozen but not clean-commit CI."
        ],
        "shards":records
    }
    destination=a.output.resolve()
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":report["status"],"passed":232,
                      "optional_skips_elsewhere":report["optional_skips_elsewhere"],
                      "output":str(destination)}))
    return 0

if __name__=="__main__":
    try: raise SystemExit(main())
    except (OSError,KeyError,AssertionError,ValueError,AttributeError) as error:
        print("E28 verify error:",error,file=sys.stderr)
        raise SystemExit(1)
