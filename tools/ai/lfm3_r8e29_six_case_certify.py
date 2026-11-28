#!/usr/bin/env python3
"""R8-E29 independent six-case Q6/BF16 certificate for a SINGLE Rudy executable.

Requires actual first-party Rudy suite logs and raw native token traces, official
BF16 reference data + exact independent upstream Jinja prompt token IDs.
Does NOT run, bypass or substitute the Rudy native inference engine.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from lfm3_quality_preset import (
    BF16_BYTES, BF16_SHA, PINNED_REFERENCES, ROOT, compare_independent_bf16,
    resolve_verified_model, sha256,
)
from lfm3_r8e29_extended_quality import (
    CASES as E29_CASES, checked_comparison,
    PASS as SUITE_PASS, SUMMARY as SUITE_SUMMARY,
)

OLD = ("hi", "math_id", "utf8_system")
OLD_REFS = {
    "hi": "docs/audits/2026-11-02-rudy-r8e25-hi-stop-eos-bf16-rerun.json",
    "math_id": "docs/audits/2026-11-02-rudy-r8e25-math-id-bf16-official-rerun.json",
    "utf8_system": "docs/audits/2026-11-02-rudy-r8e25-utf8-bf16-official-rerun.json",
}


def verify_old_case(case: str, evidence: dict, native: dict, reference: dict,
                    suite_log: str, binary_sha: str, model_sha: str) -> dict:
    if case not in OLD:
        raise ValueError("unlisted old case")
    if (evidence.get("case") != case or evidence.get("rudy_exit_code") != 0
            or evidence.get("rudy_suite_passed") is not True
            or evidence.get("status") != "SCOPED_BF16_PARITY_PASS"):
        raise ValueError("failed/inconsistent first-party Rudy suite outcome")
    if (evidence.get("model_preset") != "quality" or
            evidence.get("model_variant") != "Q6_K" or
            evidence.get("official_model_sha256_reverified") != model_sha or
            evidence.get("first_party_executable_sha256") != binary_sha):
        raise ValueError("wrong model or executable SHA source")
    if (evidence.get("official_bf16_reference_sha256") !=
            PINNED_REFERENCES[case][0]):
        raise ValueError("old BF16 reference bytes not pinned")
    if (SUITE_PASS not in suite_log or SUITE_SUMMARY not in suite_log):
        raise ValueError("missing original full native suite PASS proof")
    if native.get("stop_on_eos") is not PINNED_REFERENCES[case][1]:
        raise ValueError("wrong native EOS policy")
    comparison = compare_independent_bf16(native, reference, "Q6_K")
    if not comparison["full_reference_pass"]:
        raise ValueError("old case has missing or mismatching greedy tokens")
    if evidence.get("comparison", {}).get("matching_prefix_tokens") != comparison["matching_prefix_tokens"]:
        raise ValueError("old quality manifest has inconsistent comparison")
    return {"case":case, "tokens":comparison["reference_token_count"],
            "first_id":comparison["native_first_token"],
            "status":"FULL_BF16_TOKEN_PARITY_PASS"}


def verify_new_case(case: str, native: dict, reference: dict,
                    official_prompt: dict, native_log: str) -> dict:
    if case not in E29_CASES:
        raise ValueError("unlisted new case")
    if SUITE_PASS not in native_log or SUITE_SUMMARY not in native_log:
        raise ValueError("missing full original native suite PASS evidence")
    result = checked_comparison(case,native,reference,official_prompt)
    if not result["full_8token_parity"]:
        raise ValueError("new case diverged from real official BF16")
    return {"case":case,"tokens":8,"first_id":result["first_native_token"],
            "status":"FULL_BF16_TOKEN_PARITY_PASS"}


def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe",type=Path,default=ROOT/"build/r8e29_quality/Release/rudy_test.exe")
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    exe=args.exe.resolve()
    if not exe.is_file() or exe.name not in ("rudy_test.exe", "rudy_test"):
        ap.error("native Rudy binary not available")
    checkpoint=ROOT/"build/lfm3_r8e8_official/model.safetensors"
    if (not checkpoint.is_file() or checkpoint.stat().st_size!=BF16_BYTES
            or sha256(checkpoint)!=BF16_SHA):
        ap.error("official LiquidAI BF16 original model checkpoint cannot be verified")
    model, spec = resolve_verified_model("quality")
    binary_sha=sha256(exe)
    upstream_path=ROOT/"docs/audits/2026-11-02-rudy-r8e7-upstream-jinja-chat-oracle.json"
    if sha256(upstream_path) != "b4c4509ef07fdaa1d86a81a24e04fa622b84f8c7dc5a9b8e4ca2da41cbbd42f2":
        ap.error("upstream independent Jinja/tokenizer oracle bytes changed")
    upstream=json.loads(upstream_path.read_text(encoding="utf-8"))
    if upstream.get("official_jinja_sha256")!="f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818" or \
       upstream.get("official_tokenizer_sha256")!="7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701":
        ap.error("upstream tokenizer/Jinja source SHA mismatch")
    canonical={c["name"]:c for c in upstream["cases"]}
    rows=[]
    evidence_hashes=[]
    for case in OLD:
        manifest=ROOT/f"docs/audits/2026-11-02-rudy-r8e29-q6-{case}-same-build.json"
        raw=manifest.with_suffix(".native.json")
        log=manifest.with_suffix(".rudy.log")
        ref=ROOT/OLD_REFS[case]
        if not all(p.is_file() for p in (manifest,raw,log,ref)):
            ap.error("missing real first-party old-case evidence: "+case)
        if sha256(ref)!=PINNED_REFERENCES[case][0]:
            ap.error("old case official BF16 source JSON bytes have changed: "+case)
        source=json.loads(ref.read_text(encoding="utf-8"))
        native=json.loads(raw.read_text(encoding="utf-8"))
        if native.get("prompt_token_ids")!=canonical[case]["token_ids"]:
            ap.error("old case has unrecognized original upstream Jinja tokens")
        evidence=json.loads(manifest.read_text(encoding="utf-8"))
        row=verify_old_case(case,evidence,native,source,log.read_text(encoding="utf-8",errors="replace"),
                            binary_sha,spec["sha256"])
        rows.append(row)
        evidence_hashes.extend([{"path":str(p.relative_to(ROOT)),"sha256":sha256(p)}
                                for p in (manifest,raw,log,ref)])
    new_report_path=ROOT/"docs/audits/2026-11-02-rudy-r8e29-extended-native-vs-bf16.json"
    new_report=json.loads(new_report_path.read_text(encoding="utf-8"))
    if new_report.get("status")!="SCOPED_THREE_CASE_PARITY_PASS" or \
       new_report.get("rudy_binary_sha256")!=binary_sha or \
       new_report.get("official_q6_gguf_sha256")!=spec["sha256"]:
        ap.error("new case report is stale or failed")
    reports=new_report.get("cases")
    if not isinstance(reports,list) or len(reports)!=len(E29_CASES) or \
       set(x.get("case") for x in reports)!=set(E29_CASES):
        ap.error("new report has missing/duplicate case names")
    for case in E29_CASES:
        source=ROOT/f"docs/audits/2026-11-02-rudy-r8e29-official-bf16-{case}8.json"
        raw=ROOT/f"build/r8e29_quality/quality-traces/{case}-rudy-q6-8.json"
        log=ROOT/f"build/r8e29_quality/quality-traces/{case}-native.log"
        if not all(p.is_file() for p in (source,raw,log)):
            ap.error("missing original new-case sources")
        ref=json.loads(source.read_text(encoding="utf-8"))
        native=json.loads(raw.read_text(encoding="utf-8"))
        matches=[entry for entry in reports if entry["case"]==case]
        entry=matches[0]
        if (entry.get("native_exit_code")!=0 or entry.get("native_status")!="PASS"
                or entry.get("native_binary_sha256")!=binary_sha
                or entry.get("model_sha256")!=spec["sha256"]
                or entry.get("bf16_sha256")!=sha256(source)
                or entry.get("native_trace_sha256")!=sha256(raw)):
            ap.error("new-case proof has stale or mismatching source: "+case)
        row=verify_new_case(case,native,ref,canonical[case],
                            log.read_text(encoding="utf-8",errors="replace"))
        rows.append(row)
        evidence_hashes.extend([{"path":str(p.relative_to(ROOT)),"sha256":sha256(p)}
                                for p in (source,raw,log)])
    if len(rows)!=6 or len({x["case"] for x in rows})!=6:
        ap.error("missing or duplicated cases")
    tokens=sum(x["tokens"] for x in rows)
    if tokens!=43:
        ap.error("incorrect six-case reference token count")
    output={
        "status":"SCOPED_SIX_CASE_BF16_PARITY_PASS",
        "production_gate":"NO_GO",
        "number_of_cases":len(rows),
        "matching_independent_bf16_token_ids":tokens,
        "rudy_executable":str(exe),"rudy_executable_sha256":binary_sha,
        "model":str(model),"official_q6_gguf_sha256":spec["sha256"],
        "actual_verified_official_bf16_checkpoint_sha256":BF16_SHA,
        "official_upstream_tokenizer_reference_sha256":sha256(upstream_path),
        "cases":rows, "source_hashes":evidence_hashes,
        "limitations":[
            "Six short synthetic prompts only, not 30+ natural multilingual cases.",
            "No 256k full context, independent long-context forced-token logits or general model IQ certification.",
            "Same executable binary; newly modified native test fixture means 232-suite gate must be retested for this binary.",
            "No production Instabox 4 vCPU/8GiB CPU/RAM/HTTP latency certification."
        ]
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("RUDY_R8E29_SIX_CASE",output["status"],"cases",len(rows),"tokens",tokens,
          "binary_sha",binary_sha[:16])
    return 0


if __name__=="__main__":
    raise SystemExit(main())
