#!/usr/bin/env python3
"""R8-E29 new upstream Jinja cases: actual offline BF16 versus native Rudy Q6.

This script runs the FIRST-PARTY native 24-layer Rudy GGUF test and compares
against independent, PREGENERATED official BF16 inference traces. PyTorch is
never used as the runtime. Every invocation is isolated and SHA-pinned.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

from lfm3_quality_preset import (
    ROOT, BF16_SHA, BF16_BYTES, resolve_verified_model, sha256,
)

CASES = ("system_halo", "multiline", "empty_system")
E29_PREFIX = "2026-11-02-rudy-r8e29"
PASS = "<<< [1/1] PASSED testNativeLFM3OfficialTraceSuite"
SUMMARY = "Overall Result    : ALL 1 TEST SUITES PASSED SUCCESSFULLY"
EOS = 124900


def checked_comparison(name: str, native: dict, bf16: dict,
                       canonical_prompt: dict) -> dict:
    if (native.get("engine") != "Rudy native GGUF Q6_K" or
            native.get("quant_variant") != "Q6_K"):
        raise ValueError("not an original first-party Rudy Q6 trace")
    if (native.get("case") != name or bf16.get("case") != name or
            canonical_prompt.get("name") != name):
        raise ValueError("case identity mismatch")
    if bf16.get("checkpoint_sha256") != BF16_SHA or \
            bf16.get("checkpoint_bytes") != BF16_BYTES or \
            not str(bf16.get("reference","")).startswith("ACTUAL pretrained LiquidAI/"):
        raise ValueError("official BF16 source identity mismatch")
    expected_prompt = canonical_prompt["token_ids"]
    if (native.get("prompt_token_ids") != expected_prompt or
            bf16.get("prompt_token_ids") != expected_prompt or
            native.get("thinking") != canonical_prompt["thinking"] or
            bf16.get("thinking") != canonical_prompt["thinking"]):
        raise ValueError("official upstream Jinja/tokenizer prompt differs from Rudy")
    if native.get("stop_on_eos") is not False or bf16.get("stop_on_eos") is not False:
        raise ValueError("incompatible stop-on-EOS policy")
    generated = native.get("generated_token_ids")
    steps = bf16.get("generations")
    if (not isinstance(generated, list) or not isinstance(steps, list) or
            len(generated) != 8 or len(steps) != 8 or
            native.get("num_generated") != 8):
        raise ValueError("expected exact 8-token native and independent BF16 traces")
    oracle_ids = []
    for step, rec in enumerate(steps):
        if rec.get("step") != step or not isinstance(rec.get("token_id"), int):
            raise ValueError("BF16 trace non-consecutive/incomplete")
        oracle_ids.append(rec["token_id"])
    if any(type(x) is not int or x < 0 or x >= 128000 for x in generated + oracle_ids):
        raise ValueError("invalid or out-of-range generated token ID")
    prefix = 0
    for x, y in zip(generated, oracle_ids):
        if x != y: break
        prefix += 1
    return {
        "case": name, "upstream_prompt_token_count":len(expected_prompt),
        "native_8_token_ids": generated, "bf16_8_token_ids":oracle_ids,
        "first_token_equal": generated[0] == oracle_ids[0],
        "matching_prefix":prefix, "matching_tokens_by_position":sum(x == y for x,y in zip(generated,oracle_ids)),
        "full_8token_parity": prefix == 8,
        "first_divergence_position":prefix if prefix < 8 else None,
        "first_native_token":generated[0], "first_official_bf16_token":oracle_ids[0],
        "note":"Autoregressive contexts differ after first mismatched generation; later positional matches are descriptive only.",
    }


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=ROOT/"build/r8e29_quality/Release/rudy_test.exe")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--workers", type=int, choices=(1,2,4), default=4)
    p.add_argument("--only", choices=CASES, help="Check one case; full three-case gate only without --only")
    args=p.parse_args()
    if not (1 <= args.timeout <= 600): p.error("per-case timeout must be 1..600 seconds")
    exe=args.exe.resolve()
    if not exe.is_file() or exe.name not in ("rudy_test.exe", "rudy_test"):
        p.error("compiled first-party Rudy test executable required")
    checkpoint=ROOT/"build/lfm3_r8e8_official/model.safetensors"
    if (not checkpoint.is_file() or checkpoint.stat().st_size != BF16_BYTES or
            sha256(checkpoint) != BF16_SHA):
        p.error("independent official BF16 model checkpoint SHA256 mismatch")
    model, spec=resolve_verified_model("quality")
    upstream=ROOT/"docs/audits/2026-11-02-rudy-r8e7-upstream-jinja-chat-oracle.json"
    if sha256(upstream) != "b4c4509ef07fdaa1d86a81a24e04fa622b84f8c7dc5a9b8e4ca2da41cbbd42f2":
        p.error("upstream independent Jinja/tokenizer oracle bytes changed")
    canonical=json.loads(upstream.read_text(encoding="utf-8"))
    if canonical.get("official_jinja_sha256") != "f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818" or \
       canonical.get("official_tokenizer_sha256") != "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701":
        p.error("upstream LiquidAI Jinja/tokenizer source identity mismatch")
    by_name={r["name"]:r for r in canonical["cases"]}
    logs=ROOT/"build/r8e29_quality/quality-traces"
    logs.mkdir(parents=True,exist_ok=True)
    cases= [args.only] if args.only else list(CASES)
    rows=[]
    for name in cases:
        ref=ROOT/f"docs/audits/{E29_PREFIX}-official-bf16-{name}8.json"
        if not ref.is_file():
            p.error("missing independently executed BF16 trace: "+name)
        bf16=json.loads(ref.read_text(encoding="utf-8"))
        trace=logs/f"{name}-rudy-q6-8.json"
        logfile=logs/f"{name}-native.log"
        if trace.exists(): trace.unlink()
        env=os.environ.copy()
        env.update({
            "RUDY_LFM3_GGUF_PATH":str(model),
            "RUDY_LFM3_OFFICIAL_TRACE_FILE":str(trace),
            "RUDY_LFM3_OFFICIAL_TRACE_CASE":name,
            "RUDY_LFM3_OFFICIAL_TRACE_TOKENS":"8",
            "RUDY_LFM3_OFFICIAL_TRACE_STOP_ON_EOS":"0",
            "RUDY_LFM3_MATVEC_WORKERS":str(args.workers),
        })
        t=time.monotonic()
        try:
            job=subprocess.run([str(exe),"testNativeLFM3OfficialTraceSuite"],
                               cwd=ROOT,env=env,stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT,encoding="utf-8",
                               errors="replace",timeout=args.timeout)
            code=job.returncode
            txt=job.stdout
        except subprocess.TimeoutExpired as e:
            code=None;txt=str(e.stdout or "")
        logfile.write_text(txt,encoding="utf-8")
        native_pass=(code == 0 and PASS in txt and SUMMARY in txt and trace.is_file())
        result={"case":name,"native_status":"PASS" if native_pass else "FAILED_OR_TIMEOUT",
                "native_exit_code":code,"seconds":round(time.monotonic()-t,3),
                "bf16_sha256":sha256(ref),"native_log":str(logfile),
                "native_binary_sha256":sha256(exe),"model_sha256":spec["sha256"]}
        if native_pass:
            native=json.loads(trace.read_text(encoding="utf-8"))
            try:
                result.update(checked_comparison(name,native,bf16,by_name[name]))
                result["native_trace_sha256"]=sha256(trace)
            except (ValueError,KeyError,TypeError) as e:
                result["comparison_error"]=str(e)
        rows.append(result)
        print(name,result.get("native_status"),
              "match",result.get("matching_prefix"),"/8",
              "divergence",result.get("first_divergence_position"),flush=True)
    no_error=all(r["native_status"]=="PASS" and "comparison_error" not in r for r in rows)
    parity=all(r.get("full_8token_parity") for r in rows)
    full_gate=not args.only and len(rows)==3
    status=("SCOPED_THREE_CASE_PARITY_PASS" if full_gate and no_error and parity
            else "QUALITY_GAP_DETECTED" if no_error else "FAILED_NATIVE_OR_REFERENCE")
    report={
        "experiment":"R8-E29 upstream Jinja tricky cases / BF16 independent Q6 test",
        "status":status, "full_three_case_gate":full_gate,
        "production_release":"NO_GO",
        "engine":"native Rudy 24-layer LFM3 GGUF Q6_K, BF16 only independent offline oracle",
        "rudy_binary_sha256":sha256(exe),
        "official_q6_gguf_sha256":spec["sha256"],
        "actual_bf16_checkpoint_sha256":BF16_SHA,
        "upstream_jinja_oracle_sha256":sha256(upstream),
        "cases":rows,
        "limitations":["Only synthetic short chat prompts: not broad statistical quality.",
                       "Any divergent generated context makes subsequent argmax comparisons non-equivalent.",
                       "Does not certify source-clean CI, long context, Instabox CPU or multi-tenant service."],
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return 0 if status == "SCOPED_THREE_CASE_PARITY_PASS" else 1


if __name__=="__main__":
    raise SystemExit(main())
